#pragma once
#include "leaf.h"

// Internal VRAD interface. Never share a live context across lighting
// stages: both the sample sequence and the number of rays change.
namespace vertex
{
// Same 4-unit adjustment in the scalar reference and the batched pass.
inline Vector Offset(const directlight_t *dl, const Vector &position, const Vector &normal)
{
	if (dl->light.type==emit_skyambient)
		return position+4.0f*normal;
	Vector fudge;
	if (dl->light.type==emit_skylight)
		fudge=-dl->light.normal;
	else
	{
		fudge=dl->light.origin-position;
		VectorNormalize(fudge);
	}
	fudge*=4.0f;
	return position+fudge;
}

struct DirectScratch;
bool BeginDirect(bool check);
void EndDirect();
DirectScratch *CreateScratch();
void DestroyScratch(DirectScratch *scratch);
bool GatherDirect(DirectScratch *scratch, const Vector *positions, const Vector *normals,
	int count, int thread, int skip, int flags, Vector *colors);
bool BeginIndirect(bool check);
void EndIndirect();
void CountRewalk();
bool TraceIndirect(const Vector *points, const Vector *normals, int count, leafgpu::Batch *batch);
void GatherIndirect(Vector &point, Vector &normal, Vector &color, int thread, bool ignoreNormals,
	const leafgpu::Batch *batch, int index, int stride);
}
