#include "bridge.h"
#include "analysis.h"
#include <stdexcept>

namespace reference {
namespace {
void require(bool ok, const char* reason) {
    if (!ok) throw std::logic_error(reason);
}
void exitCheck(bool reversed) {
    using namespace vnav;
    Collision scene;
    auto wall = [&](float left, float right) {
        scene.addBrush({{left,-8,-8},{right,8,8}},allQueries,{});
    };
    // The inner brush can be encountered before the initial solid.
    // Its contact cannot mask the *next* wall once the box gets out.
    if (!reversed) wall(-10,10);
    wall(4,6);
    wall(15,17);
    if (reversed) wall(-10,10);
    scene.build();
    const Vec p{0,0,0}, half{1,1,1};
    for (Vec q : {p,Vec{9,0,0}}) {
        auto h = scene.traceHull(p,q,half);
        require(h.solid && h.allSolid && h.fraction==0,"embedded hull");
    }
    auto h = scene.traceHull(p,{-20,0,0},half);
    require(h.solid && !h.allSolid && h.fraction==1,"escaped hull");
    h = scene.traceHull(p,{20,0,0},half);
    require(h.solid && !h.allSolid && std::abs(h.fraction*20-(14-epsilon))<1e-5f &&
            h.normal.x==-1,"escaped hull missed the next wall");
    h = scene.traceHull(p,{20,0,0},half,Query::Vision);
    require(h.solid && !h.allSolid && std::abs(h.fraction*20-(14-epsilon))<1e-5f,
            "vision sweep stopped at an initial solid");
    h = scene.traceHull({12,0,0},{12,0,0},half);
    require(!h.solid && !h.allSolid && h.fraction==1,"stationary free hull");
}
// Real sloped brush in gm_construct. Fractions measured with GMod
// util.TraceLine and MASK_NPCSOLID_BRUSHONLY, starting 8 above the slope.
void slopeEndpointCheck() {
    using namespace vnav;
    Collision scene;
    const Halfspace face{{0,.44721353054f,.89442706108f},-762.0518798828125f,false,false};
    scene.addBrush({{-2800,-900,-530},{-2650,-760,-400}},allQueries,{&face,1});
    scene.build();
    const Vec target{-2728,-816,-444}, delta{0,0,.125f}, from=target+Vec{0,0,8};
    const auto h = scene.traceHull(from,target,{});
    require(!h.solid && h.normal.z==face.normal.z && std::abs(h.fraction-.995632708f)<1e-6f,
            "ray ending on sloped brush missed its face");
    require(!scene.traceHull(from,target+delta,{}).blocked() &&
            std::abs(scene.traceHull(from,target-delta,{}).fraction-.980313599f)<1e-6f,
            "sloped brush endpoint controls");
    // A box ending at the same face: lower corner at target.
    Vec half{.5f,.5f,.5f};
    require(scene.traceHull(from+half,target+half,half).blocked() &&
            !scene.traceHull(from+half,target+half+delta,half).blocked(),
            "swept hull endpoint");

    // Opposing faces 74/96 in the same BSP. Starting in one solid
    // should not erase a contact with its neighbour after crossing.
    Collision abutting;
    const Halfspace slope{{0,.15711505711f,.98758035898f},-14.36480712890625f,false,false};
    const Halfspace reverse{slope.normal*-1,-slope.distance,false,false};
    Bounds box{{1840,-3100,420},{1920,-2900,510}};
    abutting.addBrush(box,allQueries,{&reverse,1});
    abutting.addBrush(box,allQueries,{&slope,1});
    abutting.build();
    auto crossed = abutting.traceHull({1888,-3008,472},{1888,-3008,463.875f},{});
    require(crossed.solid && !crossed.allSolid && std::abs(crossed.fraction-.980721414f)<1e-6f,
            "lost contact after escaping through a common slope");
}

void pvsCheck() {
    vnav::Pvs p;
    p.nodes = {{{1,0,0},0,0,{1,2}}, {{0,1,0},0,1,{-1,-2}}, {{0,1,0},0,1,{-3,-4}}};
    p.clusters = {0,1,2,3};
    require(p.clusterAt({0,0,0})==0 && p.clusterAt({-1,0,0})==2,"PVS splitter equality");
    std::vector<int> hit;
    p.boxClusters({{-1,-1,0},{1,1,0}},hit);
    require(hit==std::vector<int>{3,1,2,0},"PVS back first / front FIFO");
    p.clusters[2] = -1;
    p.boxClusters({{-1,-1,0},{1,1,0}},hit);
    require(hit==std::vector<int>{3,1},"PVS solid terminator");
    p.boxClusters({{0,0,0},{1,1,0}},hit);
    require(hit==std::vector<int>{0},"PVS touching front");
    p.boxClusters({{-1,0,0},{0,1,0}},hit);
    require(hit.empty(),"PVS touching back at solid leaf");
}
void sightCheck(bool cuda) {
    using namespace vnav;
    auto flag = [](const Visibility& vis,std::size_t viewer,Id target) {
        Byte answer = 0;
        require(vis.rows.at(viewer).inherit==0,"unexpected anchor for isolated area");
        vis.rows[viewer].each([&](Sight s) {
            if (vis.targets.at(s.rank)==target) answer = s.flags;
        });
        return answer;
    };
    Mesh mesh{{7,{-50,-50,50,50},{},0,{},{}},{3,{200,-25,250,25},{},0,{},{}}};
    for (bool wall : {false,true}) {
        World w{};
        // The initial 100-wide hull overlaps the brush but can leave.
        // The wall contacts at X=125, after the exit at X=105.
        w.collision.addBrush({{45,40,30},{55,45,65}},unsigned(Query::Vision),{});
        if (wall) w.collision.addBrush({{175,-100,0},{180,100,150}},unsigned(Query::Vision),{});
        w.collision.build();
        auto v = analyzeVisibility(w,mesh,1);
        require(flag(v,1,7)==(wall ? 0 : 2),"visibility sweep exit/next obstruction");
        if (cuda) {
            auto same = [&] {
                auto cpu = analyzeVisibility(w,mesh,1);
                auto gpu = analyzeVisibility(w,mesh,1,true);
                require(gpu.cpuRetries==1 && gpu.devicePairs==1,"missing one-way CUDA retry");
                for (unsigned i=0; i<2; ++i)
                    require(flag(gpu,i,mesh[1-i].id)==flag(cpu,i,mesh[1-i].id),
                            "partial CUDA retry changed directional flags");
            };
            same(); // hull starts embedded; all point samples are free
            w.collision.addBrush({{-2,-2,30},{2,2,65}},unsigned(Query::Vision),{});
            w.collision.build();
            same(); // embedded centre needs a full CPU retry
        }
    }
    // An early out-of-range point inside the same X strip must
    // not hide a later candidate right on the range boundary.
    World empty{};
    auto nearLimit = mesh;
    nearLimit[1].bounds = {5980,-50,6020,50};
    auto far = nearLimit[1];
    far.id = 12;
    far.bounds = {6075,-125,6125,-75};
    nearLimit.push_back(far);
    auto v = analyzeVisibility(empty,nearLimit,2);
    require(flag(v,0,3)==2 && !flag(v,0,12),"X strip early exit");

    World w{};
    w.pvs.nodes = {{{1,0,0},100,0,{-1,-2}}};
    w.pvs.clusters = {0,1};
    w.pvs.stride = 1;
    w.pvs.bits = {3,3};
    mesh[0].bounds = {-5,-50,5,50};
    // Both clusters see each other, but only the wide area has samples.
    require(flag(analyzeVisibility(w,mesh,1),0,3)==0,"PVS empty thin source");
    std::swap(mesh[0],mesh[1]);
    require(flag(analyzeVisibility(w,mesh,1),0,7)==2,"PVS must follow mesh order");
}
void movementWindowCheck() {
    using namespace vnav;
    Collision scene;
    scene.addBrush({{-100,-90,-20},{100,90,0}},allQueries,{});
    scene.addBrush({{-10,-40,0},{10,40,40}},allQueries,{});
    scene.addBrush({{5,-40,0},{6,40,20}},allQueries,{}); // embedded second hit
    scene.addBrush({{18,-5,0},{20,5,30}},allQueries,{});
    scene.addBrush({{0,0,60},{55,55,70}},unsigned(Query::Vision),{});
    scene.addTerrain({25,-50,0},{25,50,4},{90,50,12},allQueries);
    // A dense footprint must go back to the BVH, never truncate.
    for (int k=0; k<40; ++k)
        scene.addBrush({{200,-5,float(8*k)},{220,5,float(8*k+2)}},allQueries,{});
    scene.build();
    Collision::MovementWindow window(scene);
    auto compare = [&](Vec p,Vec to,Vec half) {
        auto ref = scene.traceHull(p,to,half), test = window.trace(p,to,half);
        require(ref.fraction==test.fraction && ref.normal.x==test.normal.x &&
                ref.normal.y==test.normal.y && ref.normal.z==test.normal.z &&
                ref.solid==test.solid && ref.allSolid==test.allSolid && ref.terrain==test.terrain &&
                ref.sky==test.sky && ref.blocker==test.blocker,"movement window changed hull hit");
    };
    for (float x : {0.f,5.f,18.f,23.f,47.f,48.f,49.f,90.f,210.f,-200.f,0.f,
                    -20.f,20.f,60.f,-60.f,19.99f,-20.01f,0.f}) {
        for (Vec half : {Vec{},sampleHull,Vec{1,1,2}}) {
            compare({x,0,10},{x+25,0,10},half);
            compare({x,0,10},{x-25,0,10},half);
            compare({x,0,330},{x,0,-80},half);
            compare({x,0,0},{x,0,10000},half);
            compare({x,0,10},{x,0,10},half);
            compare({x,0,1},{x+70,50,50},half);
        }
    }
}

void intervalCheck() {
    using namespace vnav;
    Collision scene;
    scene.addBrush({{-400,-100,-10},{400,100,0}},allQueries,{});
    scene.addBrush({{10,-60,0},{13,60,80}},allQueries,{});
    scene.addBrush({{17,-60,136},{19,60,195}},allQueries,{});
    scene.addBrush({{40,-60,10},{42,60,210}},unsigned(Query::Vision),{});
    Halfspace incline{{-.6f,0,.8f},64,false};
    scene.addBrush({{66,-60,0},{70,60,170}},allQueries,{&incline,1});
    scene.addTerrain({80,10,0},{100,-20,160},{117,10,12},allQueries);
    scene.build();
    Collision::MovementWindow window(scene);
    require(!window.standingSpace({0,0,1},16,55,71),"uncached standing space");
    window.trace({-50,0,36},{-25,0,36},sampleHull);
    require(window.standingSpace({-50,0,epsilon},16,55,71),"clear standing space");
    require(!window.standingSpace({-50,0,0},16,55,71),"standing floor contact");
    require(!window.standingSpace({100,0,100},16,55,71),"stale window");
    window.trace({0,0,36},{25,0,36},sampleHull);
    require(!window.standingSpace({0,0,epsilon},16,55,71),"clipped standing corner");
    require(window.sameClimbThrough({0,0,0},{25,0,0},sampleHull,18,200)==80,"closed slab endpoint");
    require(window.sameClimbThrough({0,0,0},{25,0,0},sampleHull,81,200)==195,"new obstacle enters");
    for (float x : {10.f,15.f,23.f,61.f,95.f}) {
        Vec base{x,0,epsilon}, half{8,8,crouchHeight/2};
        auto solid = [&](int h) {
            Vec p{x,0,(base.z+h)+half.z};
            return window.trace(p,p,half).solid;
        };
        for (int h=0; h<=64; ++h) {
            if (!solid(h)) continue;
            int end = window.sameClimbThrough(base,base,half,h,64);
            require(h<=end && end<=64,"bad crouch bound");
            while (h<end) require(solid(++h),"skipped a free crouch step");
        }
    }
    for (float z : {0.f,epsilon,-epsilon,-11136.125f}) {
        for (float x : {0.f,25.f,50.f,75.f,100.f}) {
            for (int sign : {-1,1}) {
                Vec a{x,0,z}, b{x+25*sign,0,z};
                auto ray = [&](int height) {
                    Vec p = a, q = b;
                    p.z = q.z = (a.z+height)+sampleHull.z;
                    return window.trace(p,q,sampleHull);
                };
                for (int h=18; h<=200;) {
                    auto first = ray(h);
                    int last = window.sameClimbThrough(a,b,sampleHull,h,200);
                    require(last>=h && last<=200,"invalid climb bound");
                    while (++h<=last) {
                        auto next = ray(h);
                        require(first.fraction==next.fraction && first.solid==next.solid &&
                                first.allSolid==next.allSolid && first.blocker==next.blocker &&
                                (first.normal-next.normal).lengthSq()==0,"different skipped horizontal trace");
                    }
                }
            }
        }
    }
}

void simdCheck() {
    using namespace vnav;
    Collision scene;
    for (int k=-19; k<19; ++k) {
        float h = float((k*k)%55);
        scene.addBrush({{9.f*k,-15,h},{9.f*k+2,7,h+6}},k%3 ? allQueries : unsigned(Query::Movement),{});
    }
    scene.addTerrain({-200,60,0},{200,60,8},{50,-60,60},allQueries);
    scene.build();
    Collision::BrushHint hint;
    for (int x=-200; x<=200; x+=5) {
        for (int z=-3; z<80; z+=4) {
            const Vec p{float(x),-70,float(z)};
            for (float dx : {0.f,12.f,-110.f}) {
                Vec q{p.x+dx,70,float(60-z)};
                require(scene.blocked(p,q,Query::Vision,hint)==scene.trace(p,q,{},Query::Vision).blocked(),
                        "visibility point: SIMD / scalar mismatch");
                for (Vec half : {sampleHull,Vec{25,12,.05f}})
                    require(scene.sweepBlocked(p,q,half,hint)==scene.trace(p,q,half,Query::Vision).blocked(),
                            "visibility hull: SIMD / scalar mismatch");
            }
        }
    }
}

void sniperCheck() {
    using namespace vnav;
    auto flags = [](std::initializer_list<Point> targets,unsigned mask = 0) {
        Collision scene;
        if (mask) scene.addBrush({{450,-100,0},{500,100,80}},mask,{});
        scene.build();
        Mesh mesh;
        for (auto p : targets) {
            Rect cell{p.x-12.5f,p.y-12.5f,p.x+12.5f,p.y+12.5f};
            mesh.push_back({Id(mesh.size()+1),cell,{},0,{},{}});
        }
        // Eye and target at exactly 35.5: equality at both radii matters.
        mesh.front().spots.push_back({0,{0,0},-1.5f,1});
        analyzeSnipers(scene,mesh,1);
        return mesh.front().spots.front().flags;
    };
    require(flags({{999,0}})==1 && flags({{1000,0}})==3,"short sniper threshold");
    require(flags({{1499,0}})==3 && flags({{1500,0}})==5,"long sniper threshold");
    require(flags({{1200,0},{0,1100}})==3 && flags({{0,1100},{1200,0}})==5,
            "only new distance records extend sniper coverage");
    require(flags({{1000,0},{1200,199}})==3 && flags({{1000,0},{1200,200}})==5,
            "ideal sniper area threshold");
    require(flags({{1600,0}},unsigned(Query::Movement))==5 &&
            flags({{1600,0}},unsigned(Query::Sniper))==1,"sniper obstruction mask");
    // Sample 32 is behind the wall. A failed preliminary shot must not
    // suppress the unsampled clear long shot near the end of this row.
    for (bool closed : {false,true}) {
        Mesh mesh{{1,{1600,-812.5f,1625,812.5f},{},0,{},{}}};
        mesh[0].spots = {{0,{0,0},-1.5f,1}};
        Collision scene;
        scene.addBrush({{800,-600,0},{850,closed ? 600.f : 250.f,80}},unsigned(Query::Sniper),{});
        scene.build();
        analyzeSnipers(scene,mesh,1);
        require(mesh[0].spots.front().flags==(closed ? 1 : 5),"long shot fallback");
    }
}

void encounterCheck() {
    using namespace vnav;
    Mesh mesh{{7,{0,-25,100,25},{},0,{},{}},{8,{-25,-25,0,25},{},0,{},{}},
              {9,{100,-25,125,25},{},0,{},{}}};
    mesh[0].adjacent[East].push_back(2);
    mesh[0].adjacent[West].push_back(1);
    mesh[0].spots = {{0,{50,100},0,1},{1,{51,100},0,1},{2,{52,100},0,8},{3,{54,-100},0,1}};
    Collision scene;
    // Hidden at the west entrance, visible at X=25. From the east,
    // visible at the start. Exposed spot 2 and already-visible 3 never enter.
    scene.addBrush({{-5,45,0},{30,55,80}},unsigned(Query::Movement),{});
    scene.addBrush({{-5,45,0},{110,55,80}},unsigned(Query::Sniper),{});
    scene.build();
    analyzeEncounters(scene,mesh,3);
    const auto& paths = mesh[0].encounters;
    require(paths.size()==2 && paths[0].from==9 && paths[0].order.empty() &&
            paths[1].from==8 && paths[1].order.size()==2,"visibility at entrance");
    auto& order = paths[1].order;
    require(order[0].spot==0 && order[1].spot==1 && order[0].t==63 && order[1].t==63,
            "spot creation order / byte encounter time");
}

void sharedCoverCheck() {
    using namespace vnav;
    Mesh mesh{{7,{0,-25,100,25},{},0,{},{}},{8,{-25,-25,0,25},{},0,{},{}},
              {9,{100,-25,125,25},{},0,{},{}},{10,{25,25,75,50},{},0,{},{}}};
    mesh[0].adjacent[East].push_back(2);
    mesh[0].adjacent[West].push_back(1);
    Collision scene;
    scene.addBrush({{-10,20,0},{110,55,80}},unsigned(Query::Movement),{});
    scene.build();

    // E-W and W-E have identical sample counts. With no spots we
    // query each sample for embedding. Adding the spot casts rays on
    // the first route only; every sample there is a lateral sightline.
    auto control = mesh;
    auto probes = analyzeEncounters(scene,control,1);
    mesh[0].spots = {{1,{50,100},0,1}};
    auto across = mesh;
    auto queries = analyzeEncounters(scene,across,1);
    const auto& paths = across[0].encounters;
    require(paths.size()==2 && paths[0].order.empty() && paths[1].order.empty() &&
            probes>2 && queries==probes+probes/2,"occlusion shared across reverse routes");

    // On W-S the second step starts in the brush. Its ray can exit
    // and see the spot. Don't reuse the earlier E-W occlusion here.
    mesh[0].adjacent[South].push_back(3);
    analyzeEncounters(scene,mesh,1);
    const auto& routes = mesh[0].encounters;
    require(routes.size()==6 && routes[5].from==8 && routes[5].to==10 &&
            routes[5].order.size()==1 && routes[5].order[0].spot==1 &&
            routes[5].order[0].t==228,"embedded exit from cover");
}
} // namespace

void selfTest(bool cuda) {
    movementWindowCheck();
    intervalCheck();
    simdCheck();
    sniperCheck();
    encounterCheck();
    sharedCoverCheck();
    pvsCheck();
    sightCheck(cuda);
    exitCheck(false);
    exitCheck(true);
    slopeEndpointCheck();
    vnav::World world{};
    world.collision.addBrush({{-60,-60,-8},{60,60,0}},unsigned(vnav::Query::Movement),{});
    world.collision.build();
    world.seeds.push_back({{0,0,vnav::epsilon},{0,0,1}});
    world.pvs.nodes = {{{1,0,0},0,0,{-1,-2}}};
    world.pvs.clusters = {0,1};
    world.pvs.stride = 1;
    world.pvs.bits = {3,3};
    for (int repeat=0; repeat<4; ++repeat) {
        auto product = generate(world,Analysis::Quick,SightPass::SDK,1);
        const auto& vis = product.visibility;
        require(vis.targets==std::vector<vnav::Id>{1} && vis.rows.size()==1 &&
                vis.rows[0].entries.size()==1 && vis.rows[0].entries[0].flags==2,
                "SDK visibility lifetime");
        auto state = sample(world,true,repeat%2!=0);
        require(state.nodes==25 && state.links==80 && state.closed==16 &&
                state.areas.size()==1 && state.usedSeeds==1,"SDK lifetime or flat floor regression");
    }
}
}
