// Included by lightmap.cpp on Win64. Regular samples finish before the
// first gradient pass. Use the same storage for both: prepare points and
// sky queries ahead, but evaluate lights in the original order.
struct FaceSkyBatch
{
	struct Group
	{
		FourVectors points, normals[NUM_BUMP_VECTS + 1];
		int start, clusters[4], probe;
		SkyTerm *term;
		AmbientInput input;
	};
	Group groups[sky::Chunk];
	SkyTerm *entries;
	sky::Probe probes[sky::Chunk];
	byte masks[sky::Chunk * sky::Directions];
	int count, numProbes, next;

	void Prepare(Group &group, const SSE_SampleInfo_t &info, int numSamples, SkyTerm *entry)
	{
		group.points = info.m_Points;
		for (int i = 0; i < info.m_NormalCount; ++i)
			group.normals[i] = info.m_PointNormals[i];
		memcpy(group.clusters, info.m_Clusters, sizeof(group.clusters));

		// Same PVS gate as the consumer. For regular edge groups,
		// count only real samples, not the duplicate SSE lanes.
		group.probe = -1;
		group.term = NULL;
		for (int i = 0; i < numSamples; ++i)
		{
			if (!PVSCheck(gAmbient->pvs, group.clusters[i]))
				continue;
			sky::Probe &probe = probes[numProbes];
			MakeSkyProbe(group.points, group.normals[0], probe);
			if (entry && !g_bHDR)
			{
				entry->SetProbe(probe, group.normals, info.m_NormalCount);
				group.term = entry;
			}
			else if (entry && entry->Matches(probe, group.normals, info.m_NormalCount))
			{
				group.term = entry;
				break;
			}
			group.probe = numProbes++;
			break;
		}
	}

	void Trace()
	{
		bool ready = numProbes && SkyMasks(probes, numProbes, masks);
		for (int j = 0; j < count; ++j)
		{
			Group &g = groups[j];
			g.input.masks = ready && g.probe >= 0 ? masks + g.probe * sky::Directions : NULL;
		}
	}

	static void Restore(SSE_SampleInfo_t &info, const Group &g)
	{
		info.m_Points = g.points;
		for (int i = 0; i < info.m_NormalCount; ++i)
			info.m_PointNormals[i] = g.normals[i];
		memcpy(info.m_Clusters, g.clusters, sizeof(g.clusters));
	}

	void Add(SSE_SampleInfo_t &info, int start, int numSamples, bool last)
	{
		Group &group = groups[count++];
		group.start = start;
		Prepare(group, info, numSamples, entries ? entries + start / 4 : NULL);
		if (count < sky::Chunk && !last)
			return;
		Trace();
		for (int j = 0; j < count; ++j)
		{
			const Group &g = groups[j];
			Restore(info, g);
			GatherSampleLightAt4Points(info, g.start, min(4, info.m_NumSamples - g.start), g.input.masks, g.term);
		}
		count = numProbes = 0;
	}

	void BeginGradientPass()
	{
		next = count = numProbes = 0;
	}

	// Gradient decisions are fixed for one pass. Refill lazily so no
	// future lightstyle, face or pass can be sampled prematurely.
	const AmbientInput *Next(lightinfo_t &l, SSE_SampleInfo_t &info, int i,
							 const bool *processed, const float *gradient)
	{
		if (next == count)
		{
			next = count = numProbes = 0;
			for (int j = i; j < info.m_pFaceLight->numsamples && count < sky::Chunk; ++j)
			{
				// The caller just marked the first selected sample.
				if (j != i && !NeedsSupersample(processed, gradient, j))
					continue;
				Group &g = groups[count++];
				g.start = j;
				g.probe = -1;
				g.input.invalidBits = PrepareAmbientPoint(l, info, j);
				if (g.input.invalidBits != 15)
					Prepare(g, info, 4, NULL);
			}
			Trace();
		}
		Group &g = groups[next++];
		if (g.start != i)
			Error("Adaptive sky queue out of order at sample %d.\n", i);
		if (g.input.invalidBits != 15)
			Restore(info, g);
		return &g.input;
	}
};
