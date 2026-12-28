// Included by lightmap.cpp. Keep the SDK test and the exact addition
// order for each patch. Different patches have independent accumulators;
// parents are not reduced until every sample has been assigned.
extern bool UseSparsePatchLookup();
extern bool g_checkLeaf;

namespace
{
struct SampleBox
{
	Vector lo, hi;
	int index;

	bool Meets(const Vector &mins, const Vector &maxs) const
	{
		for (int a = 0; a < 3; ++a)
			if (mins[a] > hi[a] || maxs[a] < lo[a])
				return false;
		return true;
	}
};

// Limit scratch space even on very large faces. Most samples in a small
// consecutive run are neighbors; skip a whole run only on strict separation.
void AssignPatchSamples(int head, const sample_t *samples, LightingValue_t *lights, int count)
{
	const int batch = 256, block = 16;
	SampleBox active[batch], groups[batch/block];
	for (int base = 0; base < count; )
	{
		int last = base + min(batch, count - base);
		int used = 0;
		for (; base < last; ++base)
		{
			const sample_t &s = samples[base];
			if (VectorAvg(lights[base].m_vecLighting) < 1)
				continue;
			SampleBox &point = active[used];
			point.index = base;
			float radius = sqrt(s.area) / 2.0;
			SampleBox &bounds = groups[used/block];
			for (int a = 0; a < 3; ++a)
			{
				point.lo[a] = s.pos[a] - radius;
				point.hi[a] = s.pos[a] + radius;
				if (!(used % block))
				{
					bounds.lo[a] = point.lo[a];
					bounds.hi[a] = point.hi[a];
				}
				else
				{
					bounds.lo[a] = min(bounds.lo[a], point.lo[a]);
					bounds.hi[a] = max(bounds.hi[a], point.hi[a]);
				}
				// Unordered comparisons in the SDK cannot reject this
				// sample on this axis. Do not cull the block on it either.
				if (!IsFinite(point.lo[a]) || !IsFinite(point.hi[a]))
				{
					bounds.lo[a] = -FLT_MAX;
					bounds.hi[a] = FLT_MAX;
				}
			}
			++used;
		}
		if (!used)
			continue;
		for (int p = head; p != g_Patches.InvalidIndex(); p = g_Patches[p].ndxNext)
		{
			CPatch &patch = g_Patches[p];
			if (patch.sky || patch.child1 != g_Patches.InvalidIndex())
				continue;
			// Cached patch bounds need not equal winding bounds on displacements.
			Vector mins, maxs;
			WindingBounds(patch.winding, mins, maxs);
			for (int j = 0; j < used; j += block)
			{
				if (!groups[j/block].Meets(mins, maxs))
					continue;
				int end = min(j + block, used);
				for (int k = j; k < end; ++k)
				{
					if (!active[k].Meets(mins, maxs))
						continue;
					int i = active[k].index;
					patch.samplearea += samples[i].area;
					VectorMA(patch.samplelight, samples[i].area, lights[i].m_vecLighting, patch.samplelight);
				}
			}
		}
	}
}

struct PatchSum
{
	Vector light;
	float area;
	void Read(const CPatch &p) { light = p.samplelight; area = p.samplearea; }
	void Restore(CPatch &p) const { p.samplelight = light; p.samplearea = area; }
	bool Matches(const CPatch &p) const
	{
		return !memcmp(&light, &p.samplelight, sizeof(light)) && !memcmp(&area, &p.samplearea, sizeof(area));
	}
};

void CheckPatchSamples(int face, int head, facelight_t &fl, LightingValue_t *lights)
{
	CUtlVector<PatchSum> sums;
	for (int p = head; p != g_Patches.InvalidIndex(); p = g_Patches[p].ndxNext)
		sums[sums.AddToTail()].Read(g_Patches[p]);
	AssignPatchSamples(head, fl.sample, lights, fl.numsamples);
	int i = 0;
	for (int p = head; p != g_Patches.InvalidIndex(); p = g_Patches[p].ndxNext)
	{
		PatchSum actual;
		actual.Read(g_Patches[p]);
		sums[i].Restore(g_Patches[p]);
		sums[i++] = actual;
	}
	for (int j = 0; j < fl.numsamples; ++j)
		AddSampleToPatch(&fl.sample[j], lights[j], face);
	i = 0;
	for (int p = head; p != g_Patches.InvalidIndex(); p = g_Patches[p].ndxNext)
		if (!sums[i++].Matches(g_Patches[p]))
			Error("Direct patch sum mismatch at face %d patch %d.\n", face, p);
}
}
