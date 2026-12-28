// Included by lightmap.cpp on Win64. Each worker owns its face and
// staging storage. GPU results never cross an LDR gradient boundary
// except through the same exact-key checks used by HDR.
namespace
{
struct LocalStaging
{
	sky::FaceRay input[sky::MaxFaceRays];
	byte *dest[sky::MaxFaceRays];
	byte masks[sky::MaxFaceRays];
};

struct DirectBatch
{
	static_assert(4*sky::Chunk<=sky::MaxSun,"one regular or four adaptive rows per sample");
	struct Sample
	{
		FourVectors points, normal;
		int clusters[4], count;
		byte *local;
		SunSample *sun;

		bool Visible(const directlight_t *dl) const
		{
			for (int i=0; i<count; ++i)
				if (PVSCheck(dl->pvs,clusters[i]))
					return true;
			return false;
		}
	};
	Sample samples[4*sky::Chunk];
	int n;

	void Add(int face, int sample, int row, const FourVectors &points, const FourVectors &normal,
			 const int *clusters, int count)
	{
		Assert(n<4*sky::Chunk);
		Sample &p=samples[n++];
		p.points=points;
		p.normal=normal;
		p.count=count;
		memcpy(p.clusters,clusters,sizeof(p.clusters));
		p.local=directGPU.local ? skyReuse.Local(face,sample,row,points) : NULL;
		p.sun=NULL;
		if (directGPU.sun && p.Visible(gSkyLight))
		{
			fltx4 dot=MaxSIMD(NegSIMD(normal*gSkyLight->light.normal),Four_Zeros);
			if (TestSignSIMD(CmpEqSIMD(dot,Four_Zeros))!=15)
				p.sun=skyReuse.Sun(face,sample,row,points);
		}
	}

	// Adjacent packets aim at the same emitter. Use the SDK's actual
	// cone/normal/fade test, without committing any lighting results.
	int Pack(LocalStaging &s, int thread)
	{
		const LocalTargets &lights=*skyReuse.lights;
		int used=0;
		for (directlight_t *dl=activelights; dl; dl=dl->next)
		{
			int index=dl->index;
			if (index<0 || index>=lights.count || (dl->light.type!=emit_point &&
				dl->light.type!=emit_surface && dl->light.type!=emit_spotlight))
				continue;
			for (int i=0; i<n; ++i)
			{
				Sample &p=samples[i];
				if (!p.local || p.local[index] || !p.Visible(dl))
					continue;
				SSE_sampleLightOutput_t out;
				out.m_flDot[0]=Four_Zeros;
				Vector endpoint(0,0,0);
				GatherSampleStandardLightSSE(out,dl,-1,p.points,&p.normal,1,thread,0,-1,0.f,&endpoint);
				if (TestSignSIMD(CmpEqSIMD(out.m_flDot[0],Four_Zeros))==15)
					continue;
				FourVectors end;
				end.DuplicateVector(endpoint);
				if (!lights.Match(index,end))
					continue;
				sky::FaceRay &r=s.input[used];
				memcpy(r.x,&p.points.x,sizeof(r.x));
				memcpy(r.y,&p.points.y,sizeof(r.y));
				memcpy(r.z,&p.points.z,sizeof(r.z));
				r.target=SkyVec(endpoint);
				s.dest[used++]=p.local+index;
				if (used==sky::MaxFaceRays)
					return used;
			}
		}
		return used;
	}

	void Local(int thread)
	{
		// Avoid very small local launches. The normal sampler traces
		// any mask we did not supply, including all allocation misses.
		const int minimum=256;
		if (n*skyReuse.lights->count<minimum || thread<0 || thread>MAX_TOOL_THREADS)
			return;
		void *&memory=directGPU.scratch[thread];
		if (!memory)
			memory=malloc(sizeof(LocalStaging));
		if (!memory)
		{
			directGPU.Fail(DirectPass::Staging);
			return;
		}
		LocalStaging &s=*static_cast<LocalStaging *>(memory);
		int count=Pack(s,thread);
		if (count<minimum)
			return;
		if (!directGPU.traceLocal(directGPU.local,s.input,count,s.masks))
		{
			directGPU.Fail(DirectPass::LocalTrace);
			return;
		}
		int deferred=0;
		for (int i=0; i<count; ++i)
		{
			if (s.masks[i]>=16)
			{
				++deferred;
				continue;
			}
			if (directGPU.check)
			{
				const sky::FaceRay &r=s.input[i];
				FourVectors from,end;
				memcpy(&from.x,r.x,sizeof(r.x));
				memcpy(&from.y,r.y,sizeof(r.y));
				memcpy(&from.z,r.z,sizeof(r.z));
				end.DuplicateVector(Vector(r.target.x,r.target.y,r.target.z));
				fltx4 cpu=Four_Zeros;
				TestLine(from,end,&cpu,-1);
				if (EncodeShadow(cpu)!=1+s.masks[i])
					Error("CUDA direct local mask mismatch at packet %d.\n",i);
			}
			*s.dest[i]=byte(1+s.masks[i]);
		}
		InterlockedAdd64(&directGPU.localRetries,deferred);
	}

	void Sun()
	{
		sky::Probe input[sky::MaxSun];
		Sample *dest[sky::MaxSun];
		byte masks[sky::MaxSun*sky::Disc];
		int count=0;
		for (int i=0; i<n; ++i)
		{
			Sample &p=samples[i];
			if (p.sun)
			{
				MakeSkyProbe(p.points,p.normal,input[count]);
				dest[count++]=&p;
			}
		}
		if (!count)
			return;
		if (!directGPU.traceSun(directGPU.sun,input,count,masks))
		{
			directGPU.Fail(DirectPass::SunTrace);
			return;
		}
		int deferred=0;
		for (int i=0; i<count; ++i)
		{
			Sample &p=*dest[i];
			fltx4 sum=Four_Zeros;
			bool ready=true;
			for (int j=0; j<sky::Disc; ++j)
			{
				int bits=masks[i*sky::Disc+j];
				if (bits>=16)
				{
					ready=false;
					continue;
				}
				if (directGPU.check)
				{
					sky::Vec d=directGPU.delta[j];
					FourVectors end;
					end.DuplicateVector(Vector(d.x,d.y,d.z));
					end+=p.points;
					fltx4 cpu=Four_Zeros;
					TestLine_DoesHitSky(p.points,end,&cpu,true,-1);
					if (EncodeShadow(cpu)!=1+bits)
						Error("CUDA direct sun mask mismatch at packet %d direction %d.\n",i,j);
				}
				sum=AddSIMD(sum,SkyFraction(bits));
			}
			if (ready)
				p.sun->Save(input[i].recurse!=0,sum);
			else
				++deferred;
		}
		InterlockedAdd64(&directGPU.sunRetries,deferred);
	}

	void Submit(int thread)
	{
		if (directGPU.local)
			Local(thread);
		if (directGPU.sun && !InterlockedCompareExchange(&directGPU.failed,0,0))
			Sun();
	}
};
} // namespace
