#pragma once
#include "both_pass.h"
#include "sky.h"

namespace
{
BothPass *CurrentPair()
{
	using GetPair = BothPass *(*)(int);
	auto get = reinterpret_cast<GetPair>(GetProcAddress(GetModuleHandleW(NULL),"VradBothPassV1"));
	return get ? get(g_bHDR ? 1 : 0) : NULL;
}

// Enumerate the *inputs*, not a map name, file timestamp or collision-prone
// digest. Keep size, write and compare paths together.
struct SceneKey
{
	byte *data;
	size_t capacity, used;
	bool compare, ok;

	SceneKey(void *buffer = NULL, size_t size = 0, bool reading = false) :
		data(static_cast<byte *>(buffer)), capacity(size), used(0), compare(reading), ok(true) {}

	void Bytes(const void *src, size_t n)
	{
		if (!ok || !n)
			return;
		if (!src || used>MaxBytes || n>MaxBytes-used || (data && (used>capacity || n>capacity-used)))
		{
			ok = false;
			return;
		}
		if (data)
		{
			if (compare)
				ok = !memcmp(data+used,src,n);
			else
				memcpy(data+used,src,n);
		}
		used += n;
	}
	template<class T> void Value(const T &v) { Bytes(&v,sizeof(v)); }
	template<class T> void Array(const T *src, int count)
	{
		Value(count);
		Bytes(src,sizeof(*src)*size_t(count));
	}

	// Per-process bound. Never let the extra LDR snapshot compete for
	// the last physical or committed pages, even on a very large map.
	static constexpr size_t MaxBytes = 1280ull*1024*1024;

	void Geometry(const sky::Scene &scene)
	{
		// Opaque rays use this exact tree and primitive order.
		Value(scene.mins);
		Value(scene.maxs);
		Array(scene.nodes,scene.nNodes);
		Array(scene.indices,scene.nIndices);
		Value(scene.nTriangles);
		for (int i=0; i<scene.nTriangles && ok; ++i)
			Bytes(scene.triangles+i,offsetof(sky::Triangle,flags)); // excludes unused flags and padding
	}
};
}
