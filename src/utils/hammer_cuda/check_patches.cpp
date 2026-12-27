// Link against the real SDK samplehash.cpp. No GPU or map required.
#include "vrad.h"
#include "lightmap.h"
#include "../vrad/lit_patches.h"

int numfaces = 4;
CUtlVector<CPatch> g_Patches;
faceneighbor_t faceneighbor[MAX_MAP_FACES];
facelight_t facelight[MAX_MAP_FACES];
qboolean g_bLogHashData = false;

#define REQUIRE(x) do { if (!(x)) { printf("Patch check failed at line %d\n", __LINE__); return 1; } } while (0)

static void Add( int face, int x, int y, int z )
{
	int id = g_Patches.AddToTail();
	CPatch &patch = g_Patches[id];
	patch.origin.Init( x * SAMPLEHASH_VOXEL_SIZE, y * SAMPLEHASH_VOXEL_SIZE, z * SAMPLEHASH_VOXEL_SIZE );
	patch.faceNumber = face;
	PatchSampleData_AddSample( &patch, id );
}

static bool Matches( const LitPatchIndex &index, Vector *positions, int count, float radius,
					 const int *expected, int size )
{
	facelight[0].numluxels = count;
	facelight[0].luxel = positions;
	CUtlVector<CPatch*> result;
	if ( !index.Query( 0, radius, result ) || result.Count() != size )
		return false;
	for ( int i = 0; i < size; ++i )
		if ( result[i] != &g_Patches[expected[i]] )
			return false;
	return true;
}

int main()
{
	LitPatchIndex index;
	REQUIRE( !index.Active() );
	int neighbors[] = { 2, 1, 1, 0 };
	faceneighbor[0].neighbor = neighbors;
	faceneighbor[0].numneighbors = ARRAYSIZE( neighbors );

	// Insertion order is deliberately not face order or voxel order.
	Add( 2, 0, 0, 0 );      // 0
	Add( 3, 0, 0, 0 );      // 1: not a neighbor
	Add( 0, 0, 0, 0 );      // 2: same cell, after #0
	Add( 1, -1, 1, 0 );     // 3
	Add( 2, -1, 0, 0 );     // 4
	Add( 0, -1, 0, -1 );    // 5
	Add( 0, 1, 0, 0 );      // 6
	Add( 1, -256, -4, -6 ); // 7
	Add( 1, 256, 4, 6 );    // 8
	Add( 1, -1, -1, 1 );    // 9
	Add( 2, 0, 0, 1 );      // 10
	index.Build();
	REQUIRE( index.Active() );
	Vector point( 0, 0, 0 );
	int middle[] = { 0, 2 };
	int full[] = { 9, 5, 4, 3, 0, 2, 10, 6 };
	REQUIRE( Matches( index, &point, 1, 63.99f, middle, ARRAYSIZE( middle ) ) );
	REQUIRE( Matches( index, &point, 1, 64, full, ARRAYSIZE( full ) ) );
	REQUIRE( Matches( index, NULL, 0, 64, NULL, 0 ) );

	Vector endpoints[] = { g_Patches[8].origin, g_Patches[7].origin, g_Patches[8].origin };
	int ends[] = { 7, 8 };
	REQUIRE( Matches( index, endpoints, ARRAYSIZE( endpoints ), 0, ends, ARRAYSIZE( ends ) ) );
	Vector negative( -63, -63, -63 );
	REQUIRE( Matches( index, &negative, 1, 0, middle, ARRAYSIZE( middle ) ) );

	Vector outside( 328 * SAMPLEHASH_VOXEL_SIZE, 0, 0 );
	facelight[0].luxel = &outside;
	CUtlVector<CPatch*> overflow;
	REQUIRE( !index.Query( 0, 0, overflow ) && !overflow.Count() );
	index.Reset();
	REQUIRE( !index.Active() );
	index.Build();
	REQUIRE( Matches( index, &point, 1, 64, full, ARRAYSIZE( full ) ) );
	printf( "PATCH CONTROLS PASSED\n" );
	return 0;
}
