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

// Publishing the transfer table requires five times its committed size
// still free. Charge an optional, earlier ambient allocation against that
// same limit before committing it. Other processes can still change the
// budget, so this never replaces the final check at publication.
inline bool TransferFits(size_t committed, unsigned long long available, size_t extra = 0)
{
	return extra <= available && committed <= (available - extra) / 5;
}

struct BothPass
{
	PassBuffer transfers, sky, treeInputs, tree;
};
