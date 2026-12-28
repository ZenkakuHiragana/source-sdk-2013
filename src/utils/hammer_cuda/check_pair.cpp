// Exercise the same headers, SDK ray tracer and Win64 pass buffers as VRAD.
// No map, CUDA hardware, or game installation is needed.
#include "vrad.h"
#include "../hammer_cuda/rt_reuse.inc"
#include "../hammer_cuda/sky_reuse.inc"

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
	for (int i=0; i<64; ++i)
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
		REQUIRE(cache.capacity==1);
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

int main()
{
	MathLib_Init(2.2f,2.2f,0,2);
	Trees();
	Growth();
	Sunlight();
	puts("PAIR CONTROLS PASSED");
	return 0;
}
