// Included by vradstaticprops.cpp after colorVertex_t.
#include "vertex.h"

extern bool g_cudaProps, g_checkProps;
void ComputeDirectLightingAtPoint(Vector &, Vector &, Vector &, int, int, int);

namespace
{
bool vertexBsp, vertexShadows;
volatile LONG64 vertexCount;
void BeginVertexPass()
{
	vertexCount=0;
	vertexShadows=g_cudaProps && vertex::BeginDirect(g_checkProps);
	if (g_checkProps && !vertexShadows)
		Error("CUDA vertex shadow check unavailable.\n");
	if (g_cudaProps && !vertexShadows)
		Warning("CUDA vertex shadows unavailable; using CPU.\n");
	vertexBsp=g_cudaProps && numbounce>=1 && vertex::BeginIndirect(g_checkProps);
	if (g_checkProps && numbounce>=1 && !vertexBsp)
		Error("CUDA vertex BSP check unavailable.\n");
	if (g_cudaProps && numbounce>=1 && !vertexBsp)
		Warning("CUDA vertex BSP unavailable; using CPU.\n");
}
void EndVertexPass()
{
	if (vertexBsp)
		vertex::EndIndirect();
	if (vertexShadows)
		vertex::EndDirect();
	if (g_checkProps && !vertexCount)
		Error("CUDA prop check processed no eligible vertices.\n");
	if (vertexShadows || vertexBsp)
		Msg("CUDA vertex lighting %s: %lld non-solid vertices.\n",g_checkProps ? "verified" : "complete",vertexCount);
	vertexBsp=vertexShadows=false;
}
}

struct VertexQueue
{
	enum { Capacity = leafgpu::MaxVertices };
	int thread, count;
	Vector positions[Capacity], normals[Capacity];
	colorVertex_t *outputs[Capacity];
	leafgpu::Batch *batch;
	vertex::DirectScratch *lights;
	Vector colors[Capacity];

	explicit VertexQueue(int worker) : thread(worker), count(0), batch(NULL), lights(NULL)
	{
		if (vertexShadows)
			lights=vertex::CreateScratch();
		if (vertexBsp)
		{
			batch=static_cast<leafgpu::Batch *>(malloc(sizeof(*batch)));
			if (!batch && g_checkProps)
				Error("No CUDA vertex BSP scratch.\n");
		}
	}
	VertexQueue(const VertexQueue &)=delete;
	VertexQueue &operator=(const VertexQueue &)=delete;
	~VertexQueue() { free(batch); vertex::DestroyScratch(lights); }
	bool active() const { return vertexShadows || vertexBsp; }

	void append(colorVertex_t &out, const Vector &pos, const Vector &normal, int skip, int flags)
	{
		outputs[count]=&out;
		positions[count]=pos;
		normals[count]=normal;
		if (++count==Capacity)
			flush(skip,flags);
	}

	void flush(int skip, int flags)
	{
		if (!count)
			return;
		bool ignore=(flags & GATHERLFLAGS_IGNORE_NORMALS)!=0;
		bool lit=vertexShadows && vertex::GatherDirect(lights,positions,normals,count,thread,skip,flags,colors);
		bool ready=vertexBsp && vertex::TraceIndirect(positions,ignore ? NULL : normals,count,batch);
		if (g_checkProps && (!lit || (numbounce>=1 && !ready)))
			Error("CUDA vertex batch unavailable while checking (direct %d, indirect %d).\n",int(lit),int(ready));
		for (int i=0; i<count; ++i)
		{
			Vector &pos=positions[i], &normal=normals[i];
			Vector direct, indirect(0,0,0);
			if (!lit || g_checkProps)
			{
				ComputeDirectLightingAtPoint(pos,normal,direct,thread,skip,flags);
				if (g_checkProps && memcmp(direct.Base(),colors[i].Base(),3*sizeof(float)))
					Error("CUDA vertex direct mismatch at (%g %g %g): CPU (%g %g %g) GPU (%g %g %g).\n",
						pos.x,pos.y,pos.z,direct.x,direct.y,direct.z,colors[i].x,colors[i].y,colors[i].z);
			}
			if (lit)
				direct=colors[i];
			if (numbounce>=1)
				vertex::GatherIndirect(pos,normal,indirect,thread,ignore,ready ? batch : NULL,i,count);
			if (g_checkProps && numbounce>=1)
			{
				Vector cpu;
				ComputeIndirectLightingAtPoint(pos,normal,cpu,thread,true,ignore);
				if (memcmp(cpu.Base(),indirect.Base(),3*sizeof(float)))
					Error("CUDA vertex indirect mismatch at (%g %g %g): CPU (%g %g %g) GPU (%g %g %g).\n",
						pos.x,pos.y,pos.z,cpu.x,cpu.y,cpu.z,indirect.x,indirect.y,indirect.z);
			}
			colorVertex_t &out=*outputs[i];
			out.m_bValid=true;
			out.m_Position=pos;
			VectorAdd(direct,indirect,out.m_Color);
		}
		InterlockedAdd64(&vertexCount,count);
		count=0;
	}
};
