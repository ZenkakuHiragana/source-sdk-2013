//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: 
//
// $NoKeywords: $
//
//=============================================================================//

#include "vrad.h"
#ifdef MPI
#include "messbuf.h"
static MessageBuffer mb;
#endif

#define	HALFBIT

extern char		source[MAX_PATH];
extern char		vismatfile[_MAX_PATH];
extern char		incrementfile[_MAX_PATH];
extern qboolean	incremental;

/*
===================================================================

VISIBILITY MATRIX

Determine which patches can see each other
Use the PVS to accelerate if available
===================================================================
*/

#define TEST_EPSILON	0.1
#define PLANE_TEST_EPSILON  0.01 // patch must be this much in front of the plane to be considered "in front"
#define PATCH_FACE_OFFSET  0.1 // push patch origins off from the face by this amount to avoid self collisions

#define STREAM_SIZE 512

// No patch depends on another patch's transfers until BounceLight.
// Accumulate complete rows per worker to amortize CUDA submission. A last
// row can have up to MAX_PATCHES candidates even when the batch is nearly
// full; never split a row at an arbitrary ray and change its SIMD packets.
// Queue more complete rows per worker on x64. The final row can
// still grow past the target, so the extra MAX_PATCHES is required.
#ifdef _WIN64
enum { TargetTests = 65536 };
#else
enum { TargetTests = 16384 };
#endif
enum { MaxRows = 128, TransferCapacity = MAX_PATCHES + TargetTests };
struct TransferRange
{
	int patch, end;
};

#ifdef _WIN64
#include "../hammer_cuda/transfer.inc"
#endif

class CTransferMaker
{
public:
	CTransferMaker(transfer_t *transfers);
	~CTransferMaker();

	FORCEINLINE void TestMakeTransfer(const Vector &start, const Vector &stop, int receiver)
	{
		if (m_nTests >= TransferCapacity)
			Error("Too many transfer candidates in one batch.\n");
#ifdef _WIN64
		if (!pass.context || pass.check)
#endif
			g_RtEnv.AddToRayStream(m_RayStream,start,stop,&m_pResults[m_nTests]);
		m_pReceivers[m_nTests++] = receiver;
	}

	void FinishRow(int patch);
	void Flush();

private:
	int m_nTests, m_nRows;
	TransferRange m_Rows[MaxRows];
	RayTracingSingleResult *m_pResults;
	int *m_pReceivers;
	RayStream m_RayStream;
#ifdef _WIN64
	TransferBatch m_Batch;
#endif
	transfer_t *m_AllTransfers;
};

CTransferMaker::CTransferMaker(transfer_t *transfers) :
	m_nTests(0), m_nRows(0), m_AllTransfers(transfers)
{
	m_pResults = (RayTracingSingleResult *)calloc(TransferCapacity,sizeof(*m_pResults));
	m_pReceivers = (int *)malloc(TransferCapacity*sizeof(*m_pReceivers));
	if (!m_pResults || !m_pReceivers)
		Error("Out of memory preparing patch visibility.\n");
}

CTransferMaker::~CTransferMaker()
{
	free(m_pResults);
	free(m_pReceivers);
}

void CTransferMaker::FinishRow(int patch)
{
	g_RtEnv.FinishRayStream(m_RayStream);
	m_Rows[m_nRows].patch = patch;
	m_Rows[m_nRows++].end = m_nTests;
#ifdef _WIN64
	if (pass.context && m_nRows < MaxRows && m_nTests < TargetTests)
		return;
#endif
	// CPU/MPI needs the row immediately for the per-patch callback.
	Flush();
}

void CTransferMaker::Flush()
{
	if (!m_nRows)
		return;
#ifdef _WIN64
	bool traced = m_Batch.Trace(m_Rows,m_nRows,m_pReceivers);
#endif
	int first = 0;
	for (int r=0; r<m_nRows; ++r)
	{
		int from = m_Rows[r].patch, end = m_Rows[r].end;
#ifdef _WIN64
		if (pass.context && !pass.check && !traced)
		{
			// Nothing was committed on submission failure. Replay the
			// same stream and pad the same partial octants, row by row.
			const CPatch &a = g_Patches[from];
			for (int i=first; i<end; ++i)
			{
				const CPatch &b = g_Patches[m_pReceivers[i]];
				g_RtEnv.AddToRayStream(m_RayStream,a.origin+a.normal,b.origin+b.normal,&m_pResults[i]);
			}
			g_RtEnv.FinishRayStream(m_RayStream);
		}
#endif
		for (int i=first; i<end; ++i)
		{
			bool clear;
#ifdef _WIN64
			if (traced && !pass.check)
				clear = m_Batch.Visible(i);
			else
#endif
			{
				clear = m_pResults[i].HitID == -1 || m_pResults[i].HitDistance >= m_pResults[i].ray_length;
#ifdef _WIN64
				if (traced && clear != m_Batch.Visible(i))
					Error("CUDA transfer mismatch at %d -> %d (test %d, CPU %d).\n",
						from,m_pReceivers[i],i-first,int(clear));
#endif
			}
			if (clear)
				MakeTransfer(from,m_pReceivers[i],m_AllTransfers);
		}
		MakeScales(from,m_AllTransfers);
		first = end;
	}
	m_nTests = m_nRows = 0;
}

dleaf_t* PointInLeaf (int iNode, Vector const& point)
{
	if ( iNode < 0 )
		return &dleafs[ (-1-iNode) ];

	dnode_t *node = &dnodes[iNode];
	dplane_t *plane = &dplanes[ node->planenum ];

	float dist = DotProduct (point, plane->normal) - plane->dist;
	if ( dist > TEST_EPSILON )
	{
		return PointInLeaf( node->children[0], point );
	}
	else if ( dist < -TEST_EPSILON )
	{
		return PointInLeaf( node->children[1], point );
	}
	else
	{
		dleaf_t *pTest = PointInLeaf( node->children[0], point );
		if ( pTest->cluster != -1 )
			return pTest;

		return PointInLeaf( node->children[1], point );
	}
}


int ClusterFromPoint( Vector const& point )
{
	dleaf_t *leaf = PointInLeaf( 0, point );
	
	return leaf->cluster;
}

void PvsForOrigin (Vector& org, byte *pvs)
{
	int visofs;
	int cluster;

	if (!visdatasize)
	{
		memset (pvs, 255, (dvis->numclusters+7)/8 );
		return;
	}

	cluster = ClusterFromPoint( org );
	if ( cluster < 0 )
	{
		visofs = -1;
	}
	else
	{
		visofs = dvis->bitofs[ cluster ][DVIS_PVS];
	}

	if (visofs == -1)
		Error ("visofs == -1");

	DecompressVis (&dvisdata[visofs], pvs);
}


void TestPatchToPatch( int ndxPatch1, int ndxPatch2, int head, transfer_t *transfers, CTransferMaker &transferMaker, int iThread )
{
	Vector tmp;

	//
	// get patches
	//
	if( ndxPatch1 == g_Patches.InvalidIndex() || ndxPatch2 == g_Patches.InvalidIndex() )
		return;

	CPatch *patch = &g_Patches.Element( ndxPatch1 );
	CPatch *patch2 = &g_Patches.Element( ndxPatch2 );

	if (patch2->child1 != g_Patches.InvalidIndex() )
	{
		// check to see if we should use a child node instead

		VectorSubtract( patch->origin, patch2->origin, tmp );
		// SQRT( 1/4 )
		// FIXME: should be based on form-factor (ie. include visible angle, etc)
		if ( DotProduct(tmp, tmp) * 0.0625 < patch2->area )
		{
			TestPatchToPatch( ndxPatch1, patch2->child1, head, transfers, transferMaker, iThread );
			TestPatchToPatch( ndxPatch1, patch2->child2, head, transfers, transferMaker, iThread );
			return;
		}
	}

	// check vis between patch and patch2
	// if bit has not already been set
	//  && v2 is not behind light plane
	//  && v2 is visible from v1
	if ( DotProduct( patch2->origin, patch->normal ) > patch->planeDist + PLANE_TEST_EPSILON )
	{
		// push out origins from face so that don't intersect their owners
		Vector p1, p2;
		VectorAdd( patch->origin, patch->normal, p1 );
		VectorAdd( patch2->origin, patch2->normal, p2 );
		transferMaker.TestMakeTransfer(p1,p2,ndxPatch2);
	}
}


// A cluster has a single PVS. Cache the first parent and its plane in
// scan order; keep the patch-dependent self/plane tests inside the row.
struct VisibleFace
{
	int face, parent;
	Vector normal;
	float distance;
};

static void AddVisibleFace(CUtlVector<VisibleFace> &faces, int index)
{
	int first = faceParents.Element(index);
	if (first == g_Patches.InvalidIndex())
		return;
	const CPatch &p = g_Patches[first];
	VisibleFace &f = faces[faces.AddToTail()];
	f.face = index;
	f.parent = first;
	f.normal = p.normal;
	f.distance = p.planeDist;
}

static void BuildVisRow(int patchnum, const CUtlVector<VisibleFace> &faces, int head,
						transfer_t *transfers, CTransferMaker &transferMaker, int iThread)
{
	const CPatch &patch = g_Patches[patchnum];
	for (int i=0; i<faces.Count(); ++i)
	{
		const VisibleFace &face = faces[i];
		if (patch.faceNumber == face.face ||
			!(DotProduct(patch.origin,face.normal) > face.distance + PLANE_TEST_EPSILON))
			continue;
		CPatch *patch2 = &g_Patches[face.parent];
		CPatch *pNextPatch;
		// we need to do a real test
		for( ; patch2; patch2 = pNextPatch )
		{
			// next patch
			pNextPatch = NULL;
			if( patch2->ndxNextParent != g_Patches.InvalidIndex() )
			{
				pNextPatch = &g_Patches.Element( patch2->ndxNextParent );
			}

			int ndxPatch2 = patch2 - g_Patches.Base();
			TestPatchToPatch( patchnum, ndxPatch2, head, transfers, transferMaker, iThread );
		}
	}
}


struct ClusterDispList_t
{
	CUtlVector<int>	dispFaces;
};

static CUtlVector<ClusterDispList_t> g_ClusterDispFaces;

//-----------------------------------------------------------------------------
// Helps us find all displacements associated with a particular cluster
//-----------------------------------------------------------------------------
void AddDispsToClusterTable( void )
{
	g_ClusterDispFaces.SetCount( g_ClusterLeaves.Count() );

	//
	// add displacement faces to the cluster table
	//
	for( int ndxFace = 0; ndxFace < numfaces; ndxFace++ )
	{
		// search for displacement faces
		if( g_pFaces[ndxFace].dispinfo == -1 )
			continue;

		//
		// get the clusters associated with the face
		//
		if( g_FacePatches.Element( ndxFace ) != g_FacePatches.InvalidIndex() )
		{
			CPatch *pNextPatch = NULL;
			for( CPatch *pPatch = &g_Patches.Element( g_FacePatches.Element( ndxFace ) ); pPatch; pPatch = pNextPatch )
			{
				// next patch
				pNextPatch = NULL;
				if( pPatch->ndxNext != g_Patches.InvalidIndex() )
				{
					pNextPatch = &g_Patches.Element( pPatch->ndxNext );
				}

				if( pPatch->clusterNumber != g_Patches.InvalidIndex() )
				{
					int ndxDisp = g_ClusterDispFaces[pPatch->clusterNumber].dispFaces.Find( ndxFace );
					if( ndxDisp == -1 )
					{
						ndxDisp = g_ClusterDispFaces[pPatch->clusterNumber].dispFaces.AddToTail();
						g_ClusterDispFaces[pPatch->clusterNumber].dispFaces[ndxDisp] = ndxFace;
					}
				}
			}
		}
	}
}


// A displacement may also be marksurfed. Keep the two visited sets
// independent, including that duplicate, or the four-ray groups can change.
static void CollectVisibleFaces(const byte *pvs, CUtlVector<VisibleFace> &faces)
{
	int j, k, l, leafIndex;
	dleaf_t *leaf;
	byte	face_tested[MAX_MAP_FACES];
	byte	disp_tested[MAX_MAP_FACES];

	memset( face_tested, 0, numfaces ) ;
	memset( disp_tested, 0, numfaces );

	for (j=0; j<dvis->numclusters; j++)
	{
		if ( ! ( pvs[(j)>>3] & (1<<((j)&7)) ) )
		{
			continue;		// not in pvs
		}

		for ( leafIndex = 0; leafIndex < g_ClusterLeaves[j].leafCount; leafIndex++ )
		{
			leaf = dleafs + g_ClusterLeaves[j].leafs[leafIndex];

			for (k=0 ; k<leaf->numleaffaces; k++)
			{
				l = dleaffaces[leaf->firstleafface + k];
				// faces can be marksurfed by multiple leaves, but
				// don't bother testing again
				if (face_tested[l])
				{
					continue;
				}
				face_tested[l] = 1;

				AddVisibleFace(faces,l);
			}
		}

		int dispCount = g_ClusterDispFaces[j].dispFaces.Size();
		for( int ndxDisp = 0; ndxDisp < dispCount; ndxDisp++ )
		{
			int ndxFace = g_ClusterDispFaces[j].dispFaces[ndxDisp];
			if( disp_tested[ndxFace] )
				continue;

			disp_tested[ndxFace] = 1;

			AddVisibleFace(faces,ndxFace);
		}
	}
}


/*
===========
BuildVisLeafs

  This is run by multiple threads
===========
*/

transfer_t* BuildVisLeafs_Start()
{
	return (transfer_t *)calloc( 1,  MAX_PATCHES * sizeof( transfer_t ) );
}


// Every leaf patch belongs to at most one cluster list. Split only
// between rows: TestPatchToPatch order and ray-stream padding within
// a row must be independent of the worker that picked it up.
struct PatchRange
{
	int cluster, first, stop; // stop is exclusive; -1 at end of list
};

static void BuildVisRange(int threadnum, transfer_t *transfers, CTransferMaker &maker,
                          const PatchRange &range, void (*PatchCB)(int, int, CPatch *))
{
	byte pvs[(MAX_MAP_CLUSTERS+7)/8];
	DecompressVis(&dvisdata[dvis->bitofs[range.cluster][DVIS_PVS]], pvs);
	CUtlVector<VisibleFace> faces;
	CollectVisibleFaces(pvs,faces);
	for (int index = range.first; index != range.stop; index = g_Patches[index].ndxNextClusterChild)
	{
		BuildVisRow(index, faces, 0, transfers, maker, threadnum);
		maker.FinishRow(index);
		if (PatchCB)
			PatchCB(threadnum, index, &g_Patches[index]);
	}
}

// MPI consumes complete clusters and expects the callback immediately
// after each row. It never enables the asynchronous CUDA batch.
void BuildVisLeafs_Cluster(int threadnum, transfer_t *transfers, int iCluster,
                           void (*PatchCB)(int, int, CPatch *))
{
	PatchRange range = { iCluster, clusterChildren[iCluster], g_Patches.InvalidIndex() };
	if (range.first != range.stop)
	{
		CTransferMaker maker(transfers);
		BuildVisRange(threadnum, transfers, maker, range, PatchCB);
		maker.Flush();
	}
}


void BuildVisLeafs_End( transfer_t *transfers )
{
	free( transfers );
}


void BuildVisLeafs( int threadnum, void *pUserData )
{
	const PatchRange *work = static_cast<const PatchRange *>(pUserData);
	int i = GetThreadWork();
	if (i == -1)
		return;

	// Keep the scratch arrays per worker, not per range. Tiny clusters
	// can also share a submission since FinishRow seals each ray stream.
	transfer_t *transfers = BuildVisLeafs_Start();
	{
		CTransferMaker maker(transfers);
		do
		{
			BuildVisRange(threadnum, transfers, maker, work[i], NULL);
			i = GetThreadWork();
		} while (i != -1);
		maker.Flush();
	}
	BuildVisLeafs_End(transfers);
}


/*
==============
BuildVisMatrix
==============
*/
void BuildVisMatrix (void)
{
#ifdef MPI
	if ( g_bUseMPI )
	{
		RunMPIBuildVisLeafs();
	}
	else 
#endif
	{
		// A large viscluster can own most of the map. Avoid leaving
		// one thread to finish it alone while the GPU waits for rows.
		const int rowsPerTask = 512;
		CUtlVector<PatchRange> work;
		int largest = 0;
		for (int i = 0; i < dvis->numclusters; ++i)
		{
			int index = clusterChildren[i];
			int count = 0;
			while (index != g_Patches.InvalidIndex())
			{
				int first = index;
				for (int j = 0; j < rowsPerTask && index != g_Patches.InvalidIndex(); ++j)
				{
					index = g_Patches[index].ndxNextClusterChild;
					++count;
				}
				PatchRange range = { i, first, index };
				work.AddToTail(range);
			}
			largest = max(largest, count);
		}
		qprintf("Transfer tasks: %d, largest cluster %d rows.\n",work.Count(),largest);
		if (work.Count())
		{
#ifndef NO_THREAD_NAMES
			printf("%-20s ", "BuildVisLeafs:");
#endif
			// Parentheses bypass the 3-argument progress-name macro.
			(RunThreadsOn)(work.Count(), true, BuildVisLeafs, work.Base());
		}
	}
}

#ifdef _WIN64
#include "../hammer_cuda/transfer_reuse.inc"
#endif

void FreeVisMatrix (void)
{

}
