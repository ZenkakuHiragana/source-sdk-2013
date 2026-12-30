// Included by lightmap.cpp on Win64. A worker can collect regular
// samples from several faces. Drain them before reusing this storage
// for any gradient pass. Lighting is still accumulated in sample order.
struct FaceSkyBatch
{
	struct Group
	{
		FourVectors points, normals[NUM_BUMP_VECTS + 1];
		int start, clusters[4], probe;
		SkyTerm *term;
		AmbientInput input;
		SSE_SampleInfo_t *receiver; // regular groups only
	};
	// One TraceSkyV2 request. DirectBatch still stages at most
	// 4*sky::Chunk direct rows, independent of the receiver capacity.
	enum { Wide = sky::MaxBatch };
	static_assert(Wide >= int(sky::Chunk), "local face batch must fit");
	Group groups[Wide];
	SkyTerm *entries;
	sky::Probe probes[Wide];
	byte localMasks[sky::Chunk * sky::Directions];
	byte *masks;

	// DirectBatch uses one face number for the entire request.
	static bool PrefetchesDirect() { return directGPU.local || directGPU.sun; }

	void ChooseBuffer(int thread, int groupsOnFace)
	{
		masks=localMasks;
		if (!skyGPU.context || skyGPU.check || PrefetchesDirect() ||
			groupsOnFace<=sky::Chunk || thread<0 || thread>MAX_TOOL_THREADS)
			return;
		byte *&rows=skyGPU.wideMasks[thread];
		if (!rows)
			rows=static_cast<byte *>(malloc(Wide*sky::Directions));
		if (rows)
			masks=rows;
	}

	int Limit() const { return masks==localMasks ? int(sky::Chunk) : int(Wide); }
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

	// Only warm the per-face slots. All light/style iteration, color
	// and accumulation below still run in the original SDK order.
	void Prefetch(SSE_SampleInfo_t &info, lightinfo_t *l)
	{
		if (!PrefetchesDirect() || InterlockedCompareExchange(&directGPU.failed,0,0))
			return;
		DirectBatch batch;
		batch.n=0;
		if (l)
		{
			SSE_SampleInfo_t preview;
			InitSampleInfo(*l,info.m_iThread,preview);
			for (int j=0; j<count; ++j)
			{
				int sample=groups[j].start;
				VisitDirectRows(*l,preview,sample,[&](int row, int)
				{
					batch.Add(info.m_FaceNum,sample,row,preview.m_Points,preview.m_PointNormals[0],
						preview.m_Clusters,4);
				});
			}
		}
		else
		{
			for (int j=0; j<count; ++j)
			{
				const Group &g=groups[j];
				batch.Add(info.m_FaceNum,g.start,-1,g.points,g.normals[0],g.clusters,
					min(4,info.m_NumSamples-g.start));
			}
		}
		batch.Submit(info.m_iThread);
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

	void Add(SSE_SampleInfo_t &info, int start, int numSamples)
	{
		Group &group = groups[count++];
		group.start = start;
		group.receiver = &info;
		Prepare(group, info, numSamples, entries ? entries + start / 4 : NULL);
		if (count == Limit())
			FlushRegular();
	}

	void FlushRegular()
	{
		if (!count)
			return;
		// Direct-light prefetch is only enabled for single-face work.
		Prefetch(*groups[0].receiver,NULL);
		Trace();
		for (int j = 0; j < count; ++j)
		{
			const Group &g = groups[j];
			SSE_SampleInfo_t &owner = *g.receiver;
			Restore(owner, g);
			GatherSampleLightAt4Points(owner, g.start, min(4, owner.m_NumSamples - g.start), g.input.masks, g.term);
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
			for (int j = i; j < info.m_pFaceLight->numsamples && count < Limit(); ++j)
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
			Prefetch(info,&l);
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
