#pragma once
#include "both_pass.h"

namespace
{
// One process-private -both invocation. The launcher owns the pages across
// the two DLL loads. After the scene key: a negative format tag (old readers
// reject it as a count), n receiver indices, n lengths and the packed rows.
// All indices, including empty receivers, occur exactly once. Never change
// the order of coefficients in a row: that would change the floating sum.
struct TransferLayout
{
	static constexpr int Version = -2;
	static constexpr size_t Max = 4ull * 1024 * 1024 * 1024;
	static size_t Header(size_t key, int n)
	{
		return key + (1 + 2 * size_t(n)) * sizeof(int);
	}

	int *tag, *order, *counts;
	transfer_t *rows;

	TransferLayout(void *data, size_t key, int n)
	{
		tag = reinterpret_cast<int *>(static_cast<byte *>(data) + key);
		order = tag + 1;
		counts = order + n;
		rows = reinterpret_cast<transfer_t *>(counts + n);
	}

	// After producers join and before the first LDR gather, the address
	// of each nonempty row proves uniqueness: offsets strictly increase.
	// Append every empty receiver once, in patch order, as ordinary work.
	bool Finish(const CPatch *patches, int n, int issued, int entries)
	{
		int left = entries;
		for (int i = 0; i < issued; ++i)
		{
			int id = order[i], count = counts[i];
			if (id < 0 || id >= n || count <= 0 || count > left ||
				count != patches[id].numtransfers || patches[id].transfers != rows + (entries - left))
				return false;
			left -= count;
		}
		for (int id = 0; id < n; ++id)
			if (!patches[id].numtransfers)
			{
				if (issued >= n)
					return false;
				order[issued] = id;
				counts[issued++] = 0;
			}
		return !left && issued == n;
	}

	// In HDR there are no original pointers. Check the complete permutation
	// and payload bounds before installing even the first pointer.
	static const int *Attach(PassBuffer &b, size_t key, CPatch *dest, int n, int &total, int &largest)
	{
		if (!b.data || !dest || n <= 0 || key > Max || key % sizeof(int) ||
			b.bytes > Max || Header(key,n) >= b.bytes)
			return NULL;
		TransferLayout d(b.data,key,n);
		if (*d.tag != Version)
			return NULL;
		byte *seen = static_cast<byte *>(calloc(n,1));
		if (!seen)
			return NULL;
		bool valid = true;
		size_t entries = 0;
		int peak = 0;
		for (int i = 0; i < n; ++i)
		{
			int id = d.order[i], count = d.counts[i];
			if (dest[i].numtransfers || id < 0 || id >= n || seen[id] || count < 0 || count > MAX_PATCHES)
			{
				valid = false;
				break;
			}
			seen[id] = 1;
			entries += count;
			peak = max(peak,count);
		}
		free(seen);
		if (!valid || Header(key,n) + entries * sizeof(transfer_t) != b.bytes)
			return NULL;
		transfer_t *row = d.rows;
		for (int i = 0; i < n; ++i)
		{
			CPatch &p = dest[d.order[i]];
			p.numtransfers = d.counts[i];
			p.transfers = p.numtransfers ? row : NULL;
			row += p.numtransfers;
		}
		total = int(entries);
		largest = peak;
		return d.order;
	}
};

// Write phase only. A zero byte count means the launcher may not reuse
// this allocation. Every successful claim stays valid through LDR bounces,
// including when later rows have to fall back to calloc.
struct TransferPages
{
	static constexpr size_t Chunk = 2ull * 1024 * 1024;
	SRWLOCK lock = SRWLOCK_INIT;
	PassBuffer *owner = NULL;
	int patches = 0, issued = 0;
	size_t keyBytes = 0, limit = 0, committed = 0, next = 0;
	bool full = false;

	bool Grow(size_t n)
	{
		if (n > limit)
			return false;
		if (n <= committed)
			return true;
		size_t end = min(limit,(n + Chunk - 1) & ~(Chunk - 1));
		if (!VirtualAlloc(static_cast<byte *>(owner->data) + committed,end - committed,
			MEM_COMMIT,PAGE_READWRITE))
			return false;
		committed = end;
		return true;
	}

	bool Begin(PassBuffer &b, size_t key, int n, size_t budget)
	{
		if (owner || n <= 0 || key > TransferLayout::Max || key % sizeof(int))
			return false;
		limit = min(TransferLayout::Max,budget) & ~size_t(65535);
		next = TransferLayout::Header(key,n);
		if (next >= limit)
			return false;
		b.Clear();
		b.data = VirtualAlloc(NULL,limit,MEM_RESERVE,PAGE_READWRITE);
		if (!b.data)
			return false;
		owner = &b;
		patches = n;
		keyBytes = key;
		issued = 0;
		committed = 0;
		full = false;
		if (!Grow(next))
		{
			End();
			return false;
		}
		TransferLayout d(b.data,key,n);
		*d.tag = TransferLayout::Version;
		return true;
	}

	transfer_t *Claim(int id, int count)
	{
		if (!owner)
			return NULL;
		transfer_t *row = NULL;
		AcquireSRWLockExclusive(&lock);
		if (!full && id >= 0 && id < patches && issued < patches && count > 0 &&
			count <= MAX_PATCHES && Grow(next + size_t(count) * sizeof(transfer_t)))
		{
			TransferLayout d(owner->data,keyBytes,patches);
			d.order[issued] = id;
			d.counts[issued++] = count;
			row = reinterpret_cast<transfer_t *>(static_cast<byte *>(owner->data) + next);
			next += size_t(count) * sizeof(transfer_t);
		}
		else
			full = true;
		ReleaseSRWLockExclusive(&lock);
		return row;
	}

	const int *Finish(const CPatch *src, int n, int entries)
	{
		if (!owner || full || n != patches || entries <= 0 ||
			TransferLayout::Header(keyBytes,n) + size_t(entries) * sizeof(transfer_t) != next)
			return NULL;
		TransferLayout d(owner->data,keyBytes,n);
		return d.Finish(src,n,issued,entries) ? d.order : NULL;
	}

	bool Owns(const transfer_t *row) const
	{
		return owner && uintptr_t(row) - uintptr_t(owner->data) < committed;
	}

	void End()
	{
		if (owner && !owner->bytes)
			owner->Clear();
		owner = NULL;
	}
};
}
