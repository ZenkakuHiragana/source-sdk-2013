#pragma once

#include "segment_bounds.h"
#include <algorithm>
#include <bitset>
#include <memory>
#include <new>
#include <utility>

namespace sky
{
// A long slanted brush can put the same few triangles in thousands of
// kd leaves. Give up to 64 *triangle indices* one bit each, not hit IDs:
// many unrelated surfaces have the same hit ID. Never change the SDK tree.
struct TriangleMailbox
{
	static constexpr int Slots = 64;
	static constexpr int MinRun = 3;
	// One group type must cover 1/4 of all entries. Sibling overlap
	// can lower the global floor only when local groups qualify.
	static constexpr int MajorDivisor = 4;
	static constexpr int MinorDivisor = 8;
	static constexpr int SiblingDivisor = 16;
	using Mask = unsigned long long;

	// A second, local group goes at the front. Each page numbers
	// up to 32 other triangle indices. Page is the entry for ONE
	// node: the page number (tag) and this leaf's subset (bits).
	// Tag zero means no group. The array is indexed by node, not tag.
	struct Page
	{
		unsigned bits, tag;
	};
	static constexpr int PageSize = 32;
	static constexpr int MinLocal = 2;
	static constexpr int MinReferences = 32;

	std::unique_ptr<int[]> indices;
	std::unique_ptr<Page[]> pages;

private:
	// Convert frequencies to ranks in place. The old sort workspace
	// becomes the per-page counts for prefix() when pages are present.
	static std::unique_ptr<Page[]> assignRanks(const Scene &s, int slots, bool allowLocal,
	                                           int *rank, int *order, int divisor)
	{
		// Exclude the global set before counting local candidates.
		// Final ranks: negative = untracked, [0,Slots) = global,
		// higher = local (page number, slot) via quotient and remainder.
		for (int i = 0; i < slots; ++i)
			rank[order[i]] = 0;
		constexpr int Candidate = -2;
		int potential = 0, candidates = 0;
		for (int i = 0; i < s.nTriangles; ++i)
		{
			if (allowLocal && rank[i] >= MinReferences)
			{
				++candidates;
				potential += rank[i];
				rank[i] = Candidate;
			}
			else
				rank[i] = -1;
		}
		for (int i = 0; i < slots; ++i)
			rank[order[i]] = i;

		// Even perfect grouping must meet the local cost threshold.
		if (candidates < MinLocal || divisor * potential < s.nIndices)
			return {};
		std::unique_ptr<Page[]> local(new(std::nothrow) Page[s.nNodes]());
		if (!local)
			return {};
		// Prefer triangles listed together. Group by last occurrence
		// (a locality hint, not a constraint on the ray's traversal).
		int next = Slots;
		for (int j = s.nIndices - 1; j >= 0; --j)
		{
			int &bit = rank[s.indices[j]];
			if (bit == Candidate)
				bit = next++;
		}
		// Reuse the sort workspace. Ranks are unique and below
		// nTriangles: local candidates imply all 64 slots filled.
		std::fill_n(order, s.nTriangles, 0);
		return local;
	}

	// Scratch counts start and end at zero. A tie goes to the
	// first page to reach the winning count. Ignore the global bits.
	static Page prefix(const int *src, int n, const int *rank, int *counts, int &length)
	{
		int best = 0, page = -1;
		for (int j = 0; j < n; ++j)
		{
			int bit = rank[src[j]];
			if (bit >= Slots && ++counts[bit / PageSize] > best)
			{
				page = bit / PageSize;
				best = counts[page];
			}
		}
		unsigned bits = 0;
		bool duplicate = false;
		for (int j = 0; j < n; ++j)
		{
			int bit = rank[src[j]];
			if (bit < Slots)
				continue;
			counts[bit / PageSize] = 0;
			if (bit / PageSize == page)
			{
				unsigned flag = 1u << (bit % PageSize);
				duplicate |= (bits & flag) != 0;
				bits |= flag;
			}
		}
		// Never use popcount as a list length if an index repeats.
		if (best < MinLocal || duplicate)
			return {};
		length = best;
		return {bits, unsigned(page)};
	}

	// Estimate the opportunity to skip entire local prefixes. Score
	// each possible direction across a split independently. A ray
	// might visit only one child; this never authorizes a skip.
	static bool sharedPrefixes(const Scene &s, const Page *pages)
	{
		int shared = 0;
		for (int i = 0; i < s.nNodes; ++i)
		{
			int children = s.nodes[i].children;
			if ((children & 3) == 3)
				continue;
			int first = children >> 2;
			if (first < 0 || first >= s.nNodes - 1)
				return false;
			// Internal nodes and ungrouped leaves have empty pages.
			Page a = pages[first], b = pages[first + 1];
			if (!a.bits || !b.bits || a.tag != b.tag)
				continue;
			if (!(a.bits & ~b.bits))
				shared += int(std::bitset<PageSize>(a.bits).count());
			if (!(b.bits & ~a.bits))
				shared += int(std::bitset<PageSize>(b.bits).count());
			if (MinorDivisor * shared >= s.nIndices)
				return true;
		}
		return false;
	}

public:
	// Called after SegmentBox::build. The two spare words in a leaf's box
	// describe a suffix of its index list, one bit per distinct triangle.
	// Only a returned list enables those words. Each optional prefix
	// is disjoint from the suffix. Without pages the kernel tests
	// every prefix entry, even if the list was already reordered.
	static TriangleMailbox prepare(const Scene &s, SegmentBox *boxes, bool transfers)
	{
		if (!SegmentBox::fits(s) || s.nTriangles < Slots || s.nIndices <= s.nTriangles)
			return {};

		// Host scratch: two ints per triangle and one per index, at most
		// 24 MiB under the box budget, plus up to 8 MiB for optional
		// local pages. No per-ray allocation.
		std::unique_ptr<int[]> frequency(new(std::nothrow) int[s.nTriangles]());
		std::unique_ptr<int[]> order(new(std::nothrow) int[s.nTriangles]);
		if (!frequency || !order)
			return {};
		for (int i = 0; i < s.nIndices; ++i)
		{
			int id = s.indices[i];
			if (id < 0 || id >= s.nTriangles)
				return {};
			++frequency[id];
		}
		for (int i = 0; i < s.nTriangles; ++i)
			order[i] = i;
		std::partial_sort(order.get(), order.get() + Slots, order.get() + s.nTriangles, [&](int a, int b) {
			return frequency[a] == frequency[b] ? a < b : frequency[a] > frequency[b];
		});

		// One-shot entries cannot help. Use a separate bit per selected
		// index; the ranking affects cost but not correctness.
		int slots = 0, refs = 0;
		while (slots < Slots && frequency[order[slots]] >= 2)
			refs += frequency[order[slots++]];
		// Frequency bounds the possible global suffixes from above.
		if (SiblingDivisor * refs < s.nIndices)
			return {};
		// Preserve the global-only sky path whenever it could qualify.
		// Only try pages for sky when the old frequency gate rejected
		// this scene. The actual groups must still qualify below.
		bool allowLocal = transfers || MajorDivisor * refs < s.nIndices;
		// Reserve the shared list first. If optional pages do not fit,
		// a qualifying global suffix must still be usable on its own.
		std::unique_ptr<int[]> list(new(std::nothrow) int[s.nIndices]);
		if (!list)
			return {};
		int *rank = frequency.get();
		// After this call order no longer holds the sorted indices.
		// If local is non-null, prefix() can use order as zeroed scratch.
		// Below the global floor, even perfect local grouping needs
		// a quarter of the references. Reject before allocating pages.
		int divisor = MajorDivisor * refs < s.nIndices ? MajorDivisor : MinorDivisor;
		auto local = assignRanks(s, slots, allowLocal, rank, order.get(), divisor);
		// No local pages: even putting every global reference into
		// a suffix could not make up the shortfall.
		if (!local && MajorDivisor * refs < s.nIndices)
			return {};
		std::fill_n(list.get(), s.nIndices, -1);
		int covered = 0, grouped = 0;
		for (int i = 0; i < s.nNodes; ++i)
		{
			const Node &node = s.nodes[i];
			if ((node.children & 3) != 3)
				continue;
			int first = node.children >> 2, n = node.count;
			if (first < 0 || n < 0 || first > s.nIndices || n > s.nIndices - first)
				return {};
			const int *src = s.indices + first;
			int *dst = list.get() + first;
			Mask bits = 0;
			int tail = 0;
			bool canGroup = true;
			for (int j = 0; j < n; ++j)
			{
				if (dst[j] != -1)
					return {}; // Another leaf already owns this range.
				canGroup &= s.triangles[src[j]].id == s.triangles[src[0]].id;
				int bit = rank[src[j]];
				if (bit >= 0 && bit < Slots)
				{
					Mask tag = Mask(1) << bit;
					if (bits & tag)
						canGroup = false; // popcount would not describe this suffix.
					bits |= tag;
					++tail;
				}
			}
			// Only the nearest distance and ID leave a leaf. Equal IDs
			// make even an exact distance tie independent of list order.
			int head = 0;
			Page page = {};
			if (local && canGroup && n >= MinLocal)
				page = prefix(src, n, rank, order.get(), head);
			if (!canGroup || tail < MinRun)
				tail = 0;
			if (!head && !tail)
			{
				std::copy_n(src, n, dst);
				continue;
			}
			int front = 0, middle = head, back = n - tail;
			for (int j = 0; j < n; ++j)
			{
				int bit = rank[src[j]];
				if (head && bit >= Slots && unsigned(bit / PageSize) == page.tag)
					dst[front++] = src[j];
				else if (tail && bit >= 0 && bit < Slots)
					dst[back++] = src[j];
				else
					dst[middle++] = src[j];
			}
			if (head)
			{
				local[i] = page;
				grouped += head;
			}
			if (tail)
			{
				boxes[i].mailLow = unsigned(bits);
				boxes[i].mailHigh = unsigned(bits >> 32);
				covered += tail;
			}
		}
		// Cost, not correctness: count only entries actually grouped.
		// Keep the usual global-only path at 1/4. Below that we need
		// 1/4 local AND either 1/8 global, or 1/16 global with at
		// least 1/8 of all entries in sibling-shareable prefixes.
		if (MajorDivisor * covered < s.nIndices)
		{
			if (!local || MajorDivisor * grouped < s.nIndices || SiblingDivisor * covered < s.nIndices)
				return {};
			if (MinorDivisor * covered < s.nIndices && !sharedPrefixes(s, local.get()))
				return {};
		}
		if (MinorDivisor * grouped < s.nIndices)
			local.reset();
		return {std::move(list), std::move(local)};
	}
};
} // namespace sky
