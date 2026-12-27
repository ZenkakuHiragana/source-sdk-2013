#pragma once

// Process-private storage for one -both invocation. The launcher outlives
// both DLL loads. Entries contain neither DLL pointers nor heap allocations.
struct PassBuffer
{
	void *data = nullptr;
	size_t bytes = 0;

	PassBuffer() = default;
	PassBuffer(const PassBuffer &) = delete;
	PassBuffer &operator=(const PassBuffer &) = delete;
	~PassBuffer() { Clear(); }

	void Clear()
	{
		if (data)
			VirtualFree(data,0,MEM_RELEASE);
		data = nullptr;
		bytes = 0;
	}
};

struct BothPass
{
	PassBuffer transfers, sky, treeInputs, tree;
};
