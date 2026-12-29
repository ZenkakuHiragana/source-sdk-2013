#pragma once

#include "segment_bounds.h"
#include <algorithm>
#include <memory>
#include <new>

namespace sky
{
// A long slanted brush can put the same few triangles in thousands of
// kd leaves. Give up to 64 *triangle indices* one bit each, not hit IDs:
// many unrelated surfaces have the same hit ID. Never change the SDK tree.
struct TriangleMailbox
{
	static constexpr int Slots = 64;
	// Short tails rarely repay the mask lookup. Require at least
	// one quarter of the references to qualify across the scene.
	static constexpr int MinRun = 3;
	static constexpr int CoverageDivisor = 4;
	using Mask = unsigned long long;

	// Called after SegmentBox::build. The two spare words in a leaf's box
	// describe a suffix of its index list, one bit per distinct triangle.
	// Only a returned list enables those words. Allocation failure, sparse
	// coverage or non-disjoint lists keep the original indices and kernel.
	static std::unique_ptr<int[]> prepare(const Scene &s, SegmentBox *boxes)
	{
		if (!SegmentBox::fits(s) || s.nTriangles < Slots || s.nIndices <= s.nTriangles)
			return {};

		// Host scratch: two ints per triangle and one per index, at most
		// 24 MiB under the existing box budget. No per-ray allocation.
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
		if (CoverageDivisor * refs < s.nIndices)
			return {};
		int *rank = frequency.get();
		std::fill_n(rank, s.nTriangles, -1);
		for (int i = 0; i < slots; ++i)
			rank[order[i]] = i;

		std::unique_ptr<int[]> list(new(std::nothrow) int[s.nIndices]);
		if (!list)
			return {};
		std::fill_n(list.get(), s.nIndices, -1);
		int covered = 0;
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
				if (bit >= 0)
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
			if (!canGroup || tail < MinRun)
			{
				std::copy_n(src, n, dst);
				continue;
			}
			int front = 0, back = n - tail;
			for (int j = 0; j < n; ++j)
				dst[rank[src[j]] < 0 ? front++ : back++] = src[j];
			boxes[i].mailLow = unsigned(bits);
			boxes[i].mailHigh = unsigned(bits >> 32);
			covered += tail;
		}
		// This is a cost gate, not a validity condition. Count only the
		// references we could actually put in skippable suffixes.
		if (CoverageDivisor * covered < s.nIndices)
			return {};
		return list;
	}
};
} // namespace sky
