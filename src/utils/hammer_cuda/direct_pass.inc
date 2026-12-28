// Included by sky.inc inside its private namespace. LDR queues borrow
// the sky scene. No direct work can outlive the face worker barrier.
struct DirectPass
{
	void *local, *sun;
	void *scratch[MAX_TOOL_THREADS+1];
	sky::TraceFace traceLocal;
	sky::TraceSun traceSun;
	sky::Vec delta[sky::Disc];
	volatile LONG failed;
	volatile LONG64 localRetries, sunRetries, consumed;
	bool check;

	// Report only after joining the workers; never print from a hot path.
	// A teardown failure must not overwrite the first failed operation.
	enum Failure { Staging=1, LocalTrace, SunTrace, LocalClose, SunClose };

	void Fail(Failure stage)
	{
		InterlockedCompareExchange(&failed,stage,0);
	}

	const char *FailureSite() const
	{
		switch (failed)
		{
		case Staging:    return "local staging allocation";
		case LocalTrace: return "local trace";
		case SunTrace:   return "sun trace";
		case LocalClose: return "local queue shutdown";
		case SunClose:   return "sun queue shutdown";
		default:         return "no usable GPU shadow";
		}
	}

	void Begin(bool verify)
	{
		check=verify;
		failed=0;
		localRetries=sunRetries=consumed=0;
		if (!skyReuse.faces)
		{
			if (verify)
				Error("CUDA direct check requires a matching -both sky buffer.\n");
			Warning("CUDA direct skipped: no shared sky buffer; using CPU shadows.\n");
			return;
		}
		if (g_bHDR)
			return;

		auto create=reinterpret_cast<sky::CreateDirect>(GetProcAddress(skyGPU.module,"CreateDirectV1"));
		traceLocal=reinterpret_cast<sky::TraceFace>(GetProcAddress(skyGPU.module,"TraceFaceRaysV1"));
		traceSun=reinterpret_cast<sky::TraceSun>(GetProcAddress(skyGPU.module,"TraceSunV1"));
		if (skyReuse.lights->count)
		{
			if (create && traceLocal)
				local=create(skyGPU.context,NULL);
			if (!local)
				Unavailable("local");
		}
		if (gSkyLight && SunSpread(gSkyLight)>0.0f)
		{
			DirectionalSampler_t sampler;
			for (int i=0; i<sky::Disc; ++i)
				delta[i]=SkyVec(SunOffset(gSkyLight,SunSpread(gSkyLight),sampler,i));
			if (create && traceSun)
				sun=create(skyGPU.context,delta);
			if (!sun)
				Unavailable("sun");
		}
	}

	void Unavailable(const char *kind)
	{
		if (check)
			Error("CUDA direct check unavailable for %s shadows.\n",kind);
		Warning("CUDA direct: %s queue unavailable; using CPU shadows.\n",kind);
	}

	void Close(void *&handle, const char *kind, LONG64 retries, Failure stage)
	{
		if (!handle)
			return;
		sky::Stats stats={};
		bool ok=skyGPU.destroy(handle,&stats);
		handle=NULL;
		if (!ok)
			Fail(stage);
		if (ok && !failed)
			Msg("CUDA direct %s %s: %llu packets, %llu batches, %lld deferred to CPU.\n",
				kind,check ? "verified" : "complete",stats.packets,stats.batches,retries);
	}

	void End()
	{
		Close(local,"local",localRetries,LocalClose);
		Close(sun,"sun",sunRetries,SunClose);
		for (void *&buffer : scratch)
		{
			free(buffer);
			buffer=NULL;
		}
		if (check && (failed || (!g_bHDR && !consumed)))
			Error("CUDA direct check incomplete: %s.\n",FailureSite());
		if (failed)
			Warning("CUDA direct interrupted (%s); unresolved shadows traced on CPU.\n",FailureSite());
		else if (!g_bHDR && consumed)
			Msg("CUDA direct used: %lld packets.\n",consumed);
		failed=0;
		localRetries=sunRetries=consumed=0;
		check=false;
	}
};
DirectPass directGPU={};
