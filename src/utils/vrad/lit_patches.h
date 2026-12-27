#pragma once
// CPU FinalLightFace lookup for point-hashed displacement patches.
// Build once after the SDK hash is complete. Read only during the pass.
class LitPatchIndex
{
	// The SDK implicitly wraps its scaled, possibly negative keys
	// into unsigned shorts. Decode before dividing, not afterwards.
	static int SignedKey( unsigned short key )
	{
		return key < 32768 ? int( key ) : int( key ) - 65536;
	}

	struct Entry
	{
		int x, y, z;     // unscaled coordinates in the original sample hash
		int slot;        // insertion order within this particular voxel
		int patch, next;
		static int __cdecl Compare( const Entry *a, const Entry *b )
		{
			if ( a->x != b->x ) return a->x < b->x ? -1 : 1;
			if ( a->y != b->y ) return a->y < b->y ? -1 : 1;
			if ( a->z != b->z ) return a->z < b->z ? -1 : 1;
			return a->slot - b->slot;
		}
	};

	// Keep the SDK's truncation toward zero and inclusive upper cell.
	// Substituting a sphere or rounding down at negative coordinates
	// changes the list. Check the actual union, not just the face box.
	struct Span
	{
		int lo[3], hi[3];

		void Init( const Vector &p, float radius )
		{
			for ( int i = 0; i < 3; ++i )
			{
				lo[i] = int( ( p[i] - radius ) / SAMPLEHASH_VOXEL_SIZE );
				hi[i] = int( ( p[i] + radius ) / SAMPLEHASH_VOXEL_SIZE );
			}
		}
		bool Contains( const Entry &e ) const
		{
			return lo[0] <= e.x && e.x <= hi[0] && lo[1] <= e.y && e.y <= hi[1]
				&& lo[2] <= e.z && e.z <= hi[2];
		}
	};

	CUtlVector<int> m_first;
	CUtlVector<Entry> m_entries;

	void Append( int face, CUtlVector<Entry> &dest ) const
	{
		for ( int i = m_first[face]; i >= 0; i = m_entries[i].next )
			dest.AddToTail( m_entries[i] );
	}

public:
	bool Active() const { return m_first.Count() > 0; }
	void Reset()
	{
		m_first.Purge();
		m_entries.Purge();
	}

	void Build()
	{
		m_first.SetCount( numfaces );
		for ( int i = 0; i < numfaces; ++i )
			m_first[i] = -1;

		// Derive both membership and tie breaks from the real hash.
		// Its bucket iteration order is irrelevant after sorting.
		const CUtlHash<PatchSampleData_t> &table = g_PatchSampleHashTable;
		for ( UtlHashHandle_t h = table.GetFirstHandle(); h != table.InvalidHandle(); h = table.GetNextHandle( h ) )
		{
			const PatchSampleData_t &cell = table.Element( h );
			for ( int slot = 0; slot < cell.m_ndxPatches.Count(); ++slot )
			{
				int patch = cell.m_ndxPatches[slot];
				int face = g_Patches[patch].faceNumber;
				if ( face < 0 || face >= numfaces )
					continue;
				Entry entry = { SignedKey( cell.x ) / 100, SignedKey( cell.y ) / 10,
					SignedKey( cell.z ), slot, patch, m_first[face] };
				if ( entry.x * 100 != SignedKey( cell.x ) || entry.y * 10 != SignedKey( cell.y ) )
				{
					Reset();
					return;
				}
				m_first[face] = m_entries.AddToTail( entry );
			}
		}
	}

	bool Query( int face, float radius, CUtlVector<CPatch*> &out ) const
	{
		CUtlVector<Entry> candidates;
		Append( face, candidates );
		const faceneighbor_t &neighbors = faceneighbor[face];
		for ( int i = 0; i < neighbors.numneighbors; ++i )
		{
			int neighbor = neighbors.neighbor[i];
			if ( neighbor >= 0 && neighbor < numfaces && neighbor != face )
				Append( neighbor, candidates );
		}
		if ( !candidates.Count() )
			return true;
		candidates.Sort( &Entry::Compare );

		const facelight_t &light = facelight[face];
		CUtlVector<Span> spans;
		spans.SetCount( light.numluxels );
		for ( int i = 0; i < light.numluxels; ++i )
		{
			spans[i].Init( light.luxel[i], radius );
			// Fall back if a query could span aliased 16-bit keys.
			// X has the largest multiplier (100).
			for ( int j = 0; j < 3; ++j )
				if ( spans[i].lo[j] < -327 || spans[i].hi[j] > 327 )
					return false;
		}

		bool covered = false;
		for ( int i = 0; i < candidates.Count(); ++i )
		{
			const Entry &e = candidates[i];
			if ( i && !Entry::Compare( &e, &candidates[i-1] ) )
				continue; // Duplicate neighbor, not an extra hash slot.
			if ( !i || e.x != candidates[i-1].x || e.y != candidates[i-1].y || e.z != candidates[i-1].z )
			{
				covered = false;
				for ( int j = 0; j < spans.Count(); ++j )
				{
					if ( spans[j].Contains( e ) )
					{
						covered = true;
						break;
					}
				}
			}
			if ( covered )
				out.AddToTail( &g_Patches[e.patch] );
		}
		return true;
	}
};
