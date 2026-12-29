// Exercise the same headers, SDK ray tracer and Win64 pass buffers as VRAD.
// No map, CUDA hardware, or game installation is needed.
#include "vrad.h"
#include "transfer_pages.h"
#include "../hammer_cuda/rt_reuse.inc"
#include "../hammer_cuda/sky_reuse.inc"
#include "../hammer_cuda/leaf.h"
#include "../hammer_cuda/leaf_reuse.inc"

bool g_bHDR = false;
int numfaces = 0;
dface_t *g_pFaces = NULL;
static BothPass buffers;
static bool sharing = true;

extern "C" __declspec(dllexport) BothPass *VradBothPassV2(int pass)
{
	return sharing && pass == int(g_bHDR) ? &buffers : NULL;
}

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void Fill(RayTracingEnvironment &env)
{
	for (int i=0; i<64; ++i)
	{
		float x=float(i%8)*10, y=float(i/8)*10;
		env.AddTriangle(i,Vector(x,y,i%2),Vector(x+3,y,1),Vector(x,y+4,1),Vector(1,1,1));
	}
}

static void Identical(const RayTracingEnvironment &a, const RayTracingEnvironment &b)
{
	REQUIRE(a.m_MinBound==b.m_MinBound && a.m_MaxBound==b.m_MaxBound);
	REQUIRE(a.OptimizedKDTree.Count()>1 && a.OptimizedKDTree.Count()==b.OptimizedKDTree.Count());
	REQUIRE(a.TriangleIndexList.Count()==b.TriangleIndexList.Count());
	REQUIRE(!memcmp(a.OptimizedKDTree.Base(),b.OptimizedKDTree.Base(),
		a.OptimizedKDTree.Count()*sizeof(CacheOptimizedKDNode)));
	REQUIRE(!memcmp(a.TriangleIndexList.Base(),b.TriangleIndexList.Base(),
		a.TriangleIndexList.Count()*sizeof(int32)));
	REQUIRE(a.OptimizedTriangleList.Count()==b.OptimizedTriangleList.Count());
	for (int i=0; i<a.OptimizedTriangleList.Count(); ++i)
		REQUIRE(!memcmp(&a.OptimizedTriangleList[i].m_Data.m_IntersectData,
			&b.OptimizedTriangleList[i].m_Data.m_IntersectData,offsetof(TriIntersectData_t,m_unused0)));
}

static void Trees()
{
	RayTracingEnvironment direct, ldr;
	Fill(direct);
	direct.SetupAccelerationStructure();
	Fill(ldr);
	BuildRayTree(ldr,true);
	REQUIRE(buffers.tree.data && buffers.treeInputs.data);
	Identical(direct,ldr);
	g_bHDR=true;
	for (int test=0; test<7; ++test)
	{
		RayTracingEnvironment changed;
		Fill(changed);
		TriGeometryData_t &last=changed.OptimizedTriangleList[63].m_Data.m_GeometryData;
		size_t data=buffers.tree.bytes, inputs=buffers.treeInputs.bytes;
		switch (test)
		{
		case 0: last.m_VertexCoordData[8]=1.00000011920928955078125f; break;
		case 1: ++last.m_nTriangleID; break;
		case 2: last.m_nFlags^=1; break;
		case 3: --buffers.tree.bytes; break;
		case 4: --buffers.treeInputs.bytes; break;
		case 5: changed.AddTriangle(0,Vector(0,0,0),Vector(0,1,1),Vector(1,0,1),Vector(1,1,1)); break;
		case 6: V_swap(changed.OptimizedTriangleList[2],changed.OptimizedTriangleList[3]); break;
		}
		REQUIRE(!RestoreTree(buffers,changed));
		REQUIRE(!changed.OptimizedKDTree.Count() && !changed.TriangleIndexList.Count());
		buffers.tree.bytes=data;
		buffers.treeInputs.bytes=inputs;
	}
	RayTracingEnvironment hdr;
	Fill(hdr);
	BuildRayTree(hdr,true);
	REQUIRE(!buffers.tree.data && !buffers.treeInputs.data);
	Identical(direct,hdr);
	g_bHDR=false;
	RayTracingEnvironment independent;
	Fill(independent);
	BuildRayTree(independent,false);
	REQUIRE(!buffers.tree.data && !buffers.treeInputs.data);
	Identical(direct,independent);
}

static void Growth()
{
	sky::Vec directions[sky::Directions]={};
	sky::Scene scene={};
	scene.directions=directions;
	dface_t face={};
	g_pFaces=&face;
	numfaces=1;
	for (int attempt=0; attempt<3; ++attempt)
	{
		SkyReuse cache={};
		g_bHDR=false;
		cache.Begin(scene);
		REQUIRE(cache.initial==sizeof(SkyTerm));
		size_t initial=buffers.sky.bytes;
		SkyTerm *regular=cache.ForFace(0,1);
		REQUIRE(regular);
		regular->count=1;
		if (attempt==1)
			cache.reserved=initial;
		if (attempt==2)
			cache.growthFailed=true;
		SkyTerm *extra=cache.Adaptive(0,0);
		if (attempt==0)
		{
			REQUIRE(extra && extra->count==0 && buffers.sky.bytes>initial);
			extra->count=4;
		}
		else
		{
			REQUIRE(!extra && buffers.sky.bytes==initial && !regular->adaptive[0]);
		}
		REQUIRE(regular->count==1 && !cache.EnsureSpace(1LL<<34));
		cache.End(true);
		g_bHDR=true;
		cache.Begin(scene);
		REQUIRE(cache.ForFace(0,1)==regular && regular->count==1);
		REQUIRE(cache.Adaptive(0,0)==extra && (!extra || extra->count==4));
		cache.End(true);
		REQUIRE(!buffers.sky.data);
	}
}

static void Sunlight()
{
	sky::Vec directions[sky::Directions]={};
	sky::Scene scene={};
	scene.directions=directions;
	dface_t face={};
	g_pFaces=&face;
	numfaces=1;
	FourVectors pos;
	pos.DuplicateVector(Vector(1,2,3));
	FourVectors shifted=pos;
	shifted.y.m128_f32[3]=2.0000002384185791015625f;
	fltx4 light=ReplicateX4(13.0f);
	light.m128_f32[1]=30.0f;
	light.m128_f32[2]=0.0f;
	fltx4 result=Four_Zeros;
	for (int change=0; change<6; ++change)
	{
		SkyReuse cache={};
		g_bHDR=false;
		SunKey sun={{1,0,0},{3,2,1},0.1f,0.125f};
		cache.Begin(scene,sun);
		SkyTerm *term=cache.ForFace(0,1);
		REQUIRE(term);
		for (auto &v:term->probe.position)
			v={1,2,3};
		SunSample *regular=cache.Sun(0,0,-1,pos);
		REQUIRE(regular && !regular->Read(true,result));
		regular->Save(true,light);
		if (change==5)
			cache.reserved=buffers.sky.bytes;
		SunSample *row=cache.Sun(0,2,3,pos);
		REQUIRE((row==NULL)==(change==5));
		if (row)
			row->Save(false,light);
		cache.End(true);
		switch (change)
		{
		case 1: sun.direction.x=-1; break;
		case 2: sun.spread=0.0f; break;
		case 3: sun.camera.z+=1; break;
		case 4: sun.scale*=2; break;
		}
		g_bHDR=true;
		cache.Begin(scene,sun);
		if (change>=1 && change<=4)
		{
			REQUIRE(!cache.ForFace(0,1) && !cache.Sun(0,0,-1,pos) && !buffers.sky.data);
			cache.End(true);
			continue;
		}
		REQUIRE(!cache.Sun(0,0,-1,shifted));
		REQUIRE(cache.Sun(0,0,-1,pos)==regular && regular->Read(true,result));
		REQUIRE(!memcmp(&result,&light,sizeof(result)) && !regular->Read(false,result));
		REQUIRE(cache.Sun(0,2,3,pos)==row && !cache.Sun(0,2,3,shifted));
		REQUIRE(!cache.Sun(0,1,3,pos) && !cache.Sun(0,2,4,pos) && !cache.Sun(0,4,0,pos));
		if (row)
		{
			REQUIRE(row->Read(false,result) && !memcmp(&result,&light,sizeof(result)));
			REQUIRE(!row->Read(true,result) && !cache.Sun(0,2,0,pos));
		}
		cache.End(true);
		REQUIRE(!buffers.sky.data);
	}
}

// A local shadow is keyed by its real four origins and endpoints,
// not just an index, style or sun row. Mix arena widths deliberately.
static void LocalShadows()
{
	sky::Vec directions[sky::Directions]={};
	sky::Scene scene={};
	scene.directions=directions;
	dface_t faces[2]={};
	g_pFaces=faces;
	numfaces=2;
	FourVectors pos,end;
	pos.DuplicateVector(Vector(1,2,3));
	end.DuplicateVector(Vector(4,5,6));
	FourVectors moved=pos, other=end;
	moved.z.m128_f32[2]=3.0000002384185791015625f;
	other.x.m128_f32[3]=4.000000476837158203125f;
	for (int attempt=0; attempt<4; ++attempt)
	{
		SkyReuse cache={};
		g_bHDR=false;
		LocalTargets targets={};
		numfaces=attempt==2 ? 1 : 2;
		const int light=attempt==1 ? 255 : 4;
		targets.Set(-1,pos);
		targets.Set(256,pos);
		targets.Set(light,end);
		cache.Begin(scene,{},&targets);
		targets.Set(light,other); // the arena must own its snapshot
		REQUIRE(cache.lights && cache.lights->Match(light,end));
		REQUIRE(cache.lights->count==light+1);
		REQUIRE(cache.lights->Stride()==(light==4 ? 8 : 256));
		REQUIRE(!cache.lights->Match(256,pos) && !cache.lights->Match(-1,pos));
		SkyTerm *first=cache.ForFace(0,1);
		REQUIRE(first && !cache.Local(-1,0,-1,pos));
		for (auto &v:first->probe.position)
			v={1,2,3};
		if (attempt==2)
		{
			cache.reserved=buffers.sky.bytes;
			REQUIRE(cache.initial==sizeof(SkyTerm));
			REQUIRE(!cache.Local(0,0,-1,pos) && !first->local);
			REQUIRE(!cache.Local(0,2,3,pos) && !first->shadowRows[2]);
			cache.End(false);
			REQUIRE(!buffers.sky.data);
			continue;
		}
		byte *regular=cache.Local(0,0,-1,pos);
		REQUIRE(regular && !regular[light]);
		for (int m=0; m<16; ++m)
		{
			fltx4 lit=Four_Zeros;
			for (int i=0; i<4; ++i)
				if (m & (1<<i))
					lit.m128_f32[i]=1.0f;
			regular[light]=EncodeShadow(lit);
			REQUIRE(regular[light]==1+m);
			fltx4 restored=DecodeShadow(regular[light]);
			REQUIRE(!memcmp(&lit,&restored,sizeof(lit)));
		}
		regular[light]=EncodeShadow(Four_Zeros);
		byte *last=cache.Local(0,2,3,moved);
		REQUIRE(last && !last[light]);
		last[light]=EncodeShadow(Four_Ones);
		REQUIRE(!cache.Sun(0,2,3,pos));
		SunSample *sun=cache.Sun(0,2,3,moved);
		REQUIRE(sun);
		sun->Save(false,Four_Ones);
		REQUIRE(cache.Local(0,2,1,pos) && cache.Local(0,2,1,pos)[light]==0);
		REQUIRE(cache.Adaptive(0,2) && cache.ForFace(1,1));
		cache.End(true);
		g_bHDR=true;
		if (attempt==3)
			scene.mins.z=1;
		cache.Begin(scene);
		if (attempt==3)
		{
			REQUIRE(!cache.Local(0,0,-1,pos) && !cache.lights);
			cache.End(true);
			continue;
		}
		REQUIRE(cache.lights->Match(light,end) && !cache.lights->Match(light,other));
		REQUIRE(cache.ForFace(0,1)==first && !cache.ForFace(0,2));
		REQUIRE(cache.Local(0,0,-1,pos)==regular && regular[light]==1);
		REQUIRE(!cache.Local(0,0,-1,moved) && !cache.Local(1,0,-1,pos));
		REQUIRE(cache.Local(0,2,3,moved)==last && last[light]==16);
		REQUIRE(cache.Local(0,2,1,pos)[light]==0);
		REQUIRE(!cache.Local(0,2,3,pos) && !cache.Local(0,2,0,pos));
		REQUIRE(!cache.Local(0,3,3,moved) && !cache.Local(0,2,4,moved));
		REQUIRE(!cache.Local(0,-1,3,moved) && !cache.Local(0,4,3,moved));
		REQUIRE(cache.Sun(0,2,3,moved)==sun && !cache.Sun(0,2,3,pos));
		cache.End(true);
		REQUIRE(!buffers.sky.data);
	}
}

static void SplitCases()
{
	for (int n : { 7, 8, 9, 10, 18, 19, 20, 28, 39, 63, 64, 87, 127, 503, 1981 })
	{
		RayTracingEnvironment scalar, batched;
		// Flat triangles, coincident edges and equal-cost axes at the
		// n/10 stride boundaries. Compare the entire ordered tree.
		for (int i=0; i<n; ++i)
		{
			float x = float(i%17), y = float((i/17)%17), z = float(i/289);
			Vector a(x,y,z), b(x+1,y,z), c(x,y+1,z+float(i%2));
			scalar.AddTriangle(i,a,b,c,Vector(1,1,1));
			batched.AddTriangle(i,a,b,c,Vector(1,1,1));
		}
		scalar.SetupAccelerationStructure();
		int batches = batched.SetupAccelerationStructureBatched();
		Identical(scalar,batched);
		REQUIRE(n<8 ? batches==0 : batches>0);
	}
	RayTracingEnvironment invalid;
	Fill(invalid);
	unsigned nan = 0x7fc00000u;
	memcpy(&invalid.OptimizedTriangleList[3].Vertex(1).x,&nan,sizeof(nan));
	REQUIRE(!invalid.SetupAccelerationStructureBatched());
}

int numleafs = 2;
static PassBuffer ambientBuffer;
static bool allowAmbient = true;
static int pointCount = 2;
bool AllowLeafPair() { return allowAmbient; }
static int AmbientPointCount(int leaf) { return leaf ? pointCount : 1; }

extern "C" __declspec(dllexport) PassBuffer *VradAmbientV1(int pass)
{
	return sharing && pass==int(g_bHDR) ? &ambientBuffer : NULL;
}

static void LeafCases()
{
	using namespace leafgpu;
	static Batch in, out, other;
	other.hits[0].surface.face = 9876;
	other.hits[0].flags = Visit;
	Leaf leaves[2] = {};
	Vec offsets[Directions] = {};
	Scene scene = {};
	scene.leafCount = numleafs;
	scene.leaves = leaves;
	scene.offsets = offsets;
	Sample points[2] = {};
	points[0].point.x = 11;
	points[1].point.x = 12;
	for (int i=0; i<2*Directions; ++i)
	{
		in.hits[i].surface = {i,0.5f,float(i),-float(i)};
		in.hits[i].flags = i&7;
	}
	// A full prediction is not a published LDR snapshot. Revalidate
	// inputs, then require each leaf to match or be recomputed.
	g_bHDR = false;
	sharing = true;
	// Simulate a pending transfer table too large for any current machine.
	// A normal shading pass must still be able to start afterwards.
	leafCache.Begin(scene,~size_t(0));
	REQUIRE(!leafCache.slot && !ambientBuffer.data);
	leafCache.Begin(scene);
	REQUIRE(leafCache.slot);
	leafCache.Store(1,points,2,in);
	REQUIRE(!leafCache.Matches(scene));
	leafCache.Store(0,points,1,other);
	REQUIRE(!leafCache.Load(1,points,2,&out));
	offsets[Directions-1].y = 1;
	REQUIRE(!leafCache.Matches(scene));
	offsets[Directions-1].y = 0;
	pointCount = 3;
	REQUIRE(!leafCache.Matches(scene));
	pointCount = 2;
	REQUIRE(leafCache.Matches(scene));
	leafCache.StartShading();
	REQUIRE(leafCache.Load(0,points,1,&out));
	points[1].point.x = 13;
	REQUIRE(!leafCache.Load(1,points,2,&out));
	leafCache.Store(1,points,2,other);
	REQUIRE(leafCache.leadRays==Directions && leafCache.snapshotRays==3*Directions);
	leafCache.Finish(true);
	REQUIRE(!leafCache.prepared && ambientBuffer.data);
	g_bHDR = true;
	leafCache.Begin(scene);
	REQUIRE(leafCache.Load(1,points,2,&out));
	REQUIRE(out.hits[0].surface.face==9876);
	points[1].point.x = 12;
	REQUIRE(!leafCache.Load(1,points,2,&out));
	leafCache.Finish(true);

	for (int test=0; test<11; ++test)
	{
		g_bHDR = false;
		allowAmbient = test!=7;
		sharing = test!=8;
		leafCache.Begin(scene);
		if (test==7 || test==8)
		{
			REQUIRE(!leafCache.slot && !ambientBuffer.data);
			continue;
		}
		REQUIRE(leafCache.slot);
		leafCache.Store(1,points,2,in);
		if (test!=1)
			leafCache.Store(0,points,1,other);
		leafCache.Finish(test!=2);
		if (test==1 || test==2)
		{
			REQUIRE(!ambientBuffer.data);
			continue;
		}
		REQUIRE(ambientBuffer.data);
		g_bHDR = true;
		if (test==3) --ambientBuffer.bytes;
		if (test==4) offsets[Directions-1].y = 1;
		if (test==5) pointCount = 3;
		if (test==6) ++leaves[1].boxes;
		if (test==9)
			LeafCache::Discard("leaf tracing unavailable");
		else
		{
			allowAmbient = test!=10;
			leafCache.Begin(scene);
		}
		if (test==0)
		{
			REQUIRE(leafCache.slot);
			REQUIRE(!leafCache.Load(1,points,1,&out));
			points[1].point.x = 13;
			REQUIRE(!leafCache.Load(1,points,2,&out));
			points[1].point.x = 12;
			REQUIRE(leafCache.Load(1,points,2,&out));
			REQUIRE(leafCache.snapshotRays==2*Directions);
			for (int i=0; i<2*Directions; ++i)
			{
				REQUIRE(!memcmp(&in.hits[i].surface,&out.hits[i].surface,sizeof(Impact)));
				REQUIRE(in.hits[i].flags==out.hits[i].flags);
			}
			REQUIRE(leafCache.Load(0,points,1,&out));
			REQUIRE(out.hits[0].surface.face==9876 && out.hits[0].flags==Visit);
			leafCache.Finish(true);
			REQUIRE(!ambientBuffer.data);
		}
		else
			REQUIRE(!leafCache.slot && !leafCache.Load(1,points,2,&out));
		REQUIRE(!ambientBuffer.data);
		pointCount = 2;
		offsets[Directions-1].y = 0;
		leaves[1].boxes = 0;
	}
	g_bHDR = false;
	sharing = allowAmbient = true;
}

static void TransferCases()
{
	const size_t transfer = 512u << 20, ambient = 300u << 20;
	const size_t threshold = 5 * transfer;
	REQUIRE(TransferFits(transfer,threshold));
	REQUIRE(!TransferFits(transfer,threshold-1));
	REQUIRE(!TransferFits(transfer,threshold+ambient-1,ambient));
	REQUIRE(TransferFits(transfer,threshold+ambient,ambient));
	REQUIRE(!TransferFits(transfer,ambient-1,ambient));
	PassBuffer b;
	TransferPages p;
	const size_t budget = 2 * TransferPages::Chunk;
	REQUIRE(!p.Begin(b,16,4,0));
	REQUIRE(!p.Begin(b,17,4,budget));
	REQUIRE(p.Begin(b,16,4,budget));
	REQUIRE(!p.Begin(b,16,4,budget));
	CPatch src[4] = {}, dest[4] = {};
	transfer_t *late = p.Claim(3,2), *early = p.Claim(1,1);
	REQUIRE(late && early == late+2 && p.Owns(late) && p.Owns(early));
	late[0] = {2,0.25f}; late[1] = {0,0.375f}; early[0] = {3,0.0625f};
	src[3].transfers = late;
	src[3].numtransfers = 2;
	src[1].transfers = early;
	src[1].numtransfers = 1;
	REQUIRE(!p.Finish(src,3,3) && !p.Finish(src,4,4));
	src[1].transfers = late;
	REQUIRE(!p.Finish(src,4,3));
	src[1].transfers = early;
	const int *order = p.Finish(src,4,3);
	REQUIRE(order && order[0] == 3 && order[1] == 1 && order[2] == 0 && order[3] == 2);
	int total = -1, peak = -1;
	auto attach = [&]() { return TransferLayout::Attach(b,16,dest,4,total,peak); };
	REQUIRE(!attach()); // still unpublished
	b.bytes = p.next;
	REQUIRE(p.Grow(budget)); // Back even the malformed, oversized test row.
	p.End();
	REQUIRE(b.data && !p.owner);
	--b.bytes;
	REQUIRE(!attach());
	++b.bytes;
	TransferLayout d(b.data,16,4);
	*d.tag = 0;
	REQUIRE(!attach()); // legacy count
	*d.tag = TransferLayout::Version;
	d.order[1] = 3;
	REQUIRE(!attach());
	d.order[1] = 4;
	REQUIRE(!attach());
	d.order[1] = 1;
	d.order[3] = 0;
	REQUIRE(!attach()); // duplicate empty receiver
	d.order[3] = 2;
	// Keep the total unchanged. The final size check alone must not
	// be the reason either malformed directory is rejected.
	d.counts[0] = 4;
	d.counts[1] = -1;
	REQUIRE(!attach());
	d.counts[0] = 2;
	d.counts[1] = MAX_PATCHES+1;
	const size_t before = b.bytes;
	b.bytes += size_t(MAX_PATCHES) * sizeof(transfer_t);
	REQUIRE(b.bytes <= budget && !attach());
	b.bytes = before;
	d.counts[1] = 1;
	dest[3].numtransfers = 1;
	REQUIRE(!attach());
	dest[3].numtransfers = 0;
	for (const CPatch &row : dest)
		REQUIRE(!row.transfers && !row.numtransfers);
	REQUIRE(total == -1 && peak == -1);
	REQUIRE(attach() == order && total == 3 && peak == 2);
	REQUIRE(!dest[0].transfers && !dest[2].transfers);
	REQUIRE(dest[3].transfers == late && dest[3].numtransfers == 2);
	REQUIRE(dest[1].transfers == early && dest[1].numtransfers == 1);
	REQUIRE(late[0].patch == 2 && late[1].transfer == 0.375f && early[0].patch == 3);
	b.Clear();

	struct Bad { int id, count; };
	Bad invalid[] = {{-1,1},{4,1},{0,0},{0,-1},{0,MAX_PATCHES+1}};
	for (const Bad &bad : invalid)
	{
		REQUIRE(p.Begin(b,16,4,budget));
		REQUIRE(!p.Claim(bad.id,bad.count) && p.full);
		p.End();
	}
	REQUIRE(p.Begin(b,16,1,budget));
	REQUIRE(p.Claim(0,1) && !p.Claim(0,1));
	p.End();
	REQUIRE(p.Begin(b,16,4,budget));
	transfer_t *wide = p.Claim(0,MAX_PATCHES);
	REQUIRE(wide && p.committed == budget);
	wide[0] = {1,0.5f};
	REQUIRE(!p.Claim(1,MAX_PATCHES));
	transfer_t ordinary = {};
	REQUIRE(!p.Claim(2,1) && !p.Owns(&ordinary));
	REQUIRE(p.Owns(wide) && wide[0].transfer == 0.5f);
	REQUIRE(!p.Finish(src,4,MAX_PATCHES));
	p.End();
	REQUIRE(!b.data && !p.owner && !b.bytes);
}

int main()
{
	MathLib_Init(2.2f,2.2f,0,2);
	TransferCases();
	SplitCases();
	LeafCases();
	Trees();
	Growth();
	Sunlight();
	LocalShadows();
	puts("PAIR CONTROLS PASSED");
	return 0;
}
