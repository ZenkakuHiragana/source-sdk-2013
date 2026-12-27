// Single-vertex shadows are not four different receiver positions.
// Exercise the x64 vertex exports without maps, SDK libraries or CUDA headers.
#include "module.h"
#include "sky.h"
#include <cstdio>
#include <vector>

namespace
{
bool Test( HMODULE module )
{
	auto create = reinterpret_cast<sky::Create>( GetProcAddress( module, "CreateVertexRaysV1" ) );
	auto trace = reinterpret_cast<sky::TraceVertices>( GetProcAddress( module, "TraceVertexRaysV1" ) );
	auto destroy = reinterpret_cast<sky::Destroy>( GetProcAddress( module, "DestroySkyV1" ) );
	if ( !create || !trace || !destroy )
		return false;

	// An opaque triangle at x=1, id 7. Even directions trace towards +X.
	sky::Vec directions[sky::Directions];
	for ( int i = 0; i < sky::Directions; ++i )
		directions[i] = { i % 2 ? 1.f : -1.f, 0, 0 };
	sky::Node leaf = {};
	leaf.children = 3;
	leaf.count = 1;
	int index = 0;
	sky::Triangle triangle = {{1,0,0}, 1, 7, {.25f,0,.25f,0,.25f,.25f}, 1,2,0,0};
	sky::Scene scene = {{-4,-4,-4}, {4,4,4}, 64, .001f, 8, directions,
						1, 1, 1, &leaf, &index, &triangle};
	void *context = create( &scene );
	if ( !context )
		return false;

	const sky::Vec start = {0,0,0}, beyond = {2,0,0};
	const sky::VertexRay probes[] = {
		{start,beyond,-1,-1}, {start,beyond,7,-1}, {start,{.5f,0,0},-1,-1},
		{start,start,-1,-1}, {start,start,-1,0}, {start,start,7,0},
		{start,start,-1,sky::VertexSky-1},
		// Clear in the world, blocked after transforming into the sky.
		{beyond,start,-1,sky::VertexSky}, {beyond,start,7,sky::VertexSky},
		{start,start,-1,2*sky::VertexSky}
	};
	const unsigned char expected[] = {0, 1, 1, sky::Retry, 0, 1, 1, 0, 1, sky::Retry};
	const int n = sizeof( expected );
	static_assert( sizeof( probes ) / sizeof( probes[0] ) == n, "probe count" );
	std::vector<sky::VertexRay> rays( sky::MaxVertexRays + 1 );
	for ( int i = 0; i <= sky::MaxVertexRays; ++i )
		rays[i] = probes[i % n];

	const unsigned char guard = 0xff;
	std::vector<unsigned char> out( sky::MaxVertexRays + 2, guard );
	bool ok = !trace( context, rays.data(), 0, out.data() ) &&
			  !trace( context, rays.data(), sky::MaxVertexRays + 1, out.data() );
	unsigned long long total = 0;
	for ( int count : { 1, 127, 128, 129, sky::MaxVertexRays - 1, int( sky::MaxVertexRays ) } )
	{
		out[count] = guard;
		if ( !ok || !trace( context, rays.data(), count, out.data() ) || out[count] != guard )
		{
			ok = false;
			break;
		}
		total += count;
		for ( int i = 0; i < count; ++i )
		{
			if ( out[i] != expected[i % n] )
			{
				std::fprintf( stderr, "Count %d ray %d: got %u, expected %u.\n",
							  count, i, unsigned( out[i] ), unsigned( expected[i % n] ) );
				ok = false;
				break;
			}
		}
	}
	sky::Stats stats = {};
	if ( !destroy( context, &stats ) || !ok || !stats.batches || stats.packets != total )
		return false;
	std::printf( "Vertex shadows passed: %llu rays.\n", total );
	return true;
}
}

int main()
{
	HMODULE module = hammer_cuda::LoadCompanion();
	if ( !module )
		return 1;
	bool ok = Test( module );
	FreeLibrary( module );
	return ok ? 0 : 1;
}
