#pragma once

// Process-private storage for one -both invocation. The launcher outlives
// both DLL loads. Entries contain neither DLL pointers nor heap allocations.
struct TransferPair
{
	void *data = nullptr;
	size_t bytes = 0;

	TransferPair() = default;
	TransferPair(const TransferPair &) = delete;
	TransferPair &operator=(const TransferPair &) = delete;
	~TransferPair() { Clear(); }

	void Clear()
	{
		if (data)
			VirtualFree(data,0,MEM_RELEASE);
		data = nullptr;
		bytes = 0;
	}
};
