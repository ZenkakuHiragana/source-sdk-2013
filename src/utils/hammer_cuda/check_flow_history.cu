// Standalone CUDA test. Compile just this file, not a second copy of
// flow.cu: the private queue operations are not exported by the DLL.
#include "flow.cu"

namespace
{
using namespace portal_flow;

__global__ void visit(Pool pool, Queue q, int slot, int words, U *out)
{
	Map m = {};
	m.n = 1025;
	m.words = words;
	slot += blockIdx.x;
	bool skipped = covered<true>(m, q, pool, slot, pool.might + slot * words);
	if (!lane())
		out[blockIdx.x] = skipped;
}

int History()
{
	// Same source and entry at every step. In a single bucket, keep
	// two disjoint masks. They can cover either path but NOT their union.
	constexpr int pitch = 64;
	State states[5] = {};
	U masks[5][pitch] = {};
	for (int i = 0; i < 5; ++i)
	{
		states[i].src.n = states[i].pass.n = 4;
		states[i].birth = 1;
		states[i].bands = 1;
		masks[i][0] = i == 4 ? 3u : 1u << (i & 1);
		masks[i][32] = 1; // Stale storage, not part of the mask.
	}
	Buffer<State> nodes;
	Buffer<U> bits, result;
	Buffer<Stamp> hints;
	GPU(nodes.make(5, states));
	GPU(bits.make(5 * pitch, masks[0]));
	GPU(hints.make(2));
	GPU(cudaMemset(hints.p, 0, 2 * sizeof(Stamp)));
	GPU(result.make(5));
	Pool pool = {nodes.p, bits.p, nullptr, nullptr, 5};
	Queue q = {};
	q.slots = 1;
	q.examples = hints.p;

	Stamp before[2] = {};
	const U expected[] = {0, 0, 1, 1, 0, 0, 1, 0};
	for (int step = 0; step < 8; ++step)
	{
		q.epoch = 2 + step;
		int slot = std::min(step, 4);
		if (step == 5 || step == 7)
		{
			// On step 5, reuse the same slot in the advance immediately
			// following publication. Its old hint must not cover itself.
			// On step 7, require a band absent from the older examples.
			slot = step == 5 ? 4 : 2;
			if (step == 5)
				states[slot].birth = q.epoch - 1;
			else
				states[slot].bands = 3;
			GPU(cudaMemcpy(nodes.p + slot, &states[slot], sizeof(State), cudaMemcpyHostToDevice));
		}
		if (step == 6)
			slot = 2;
		visit<<<1, 32>>>(pool, q, slot, pitch, result.p);
		GPU(cudaGetLastError());
		U skipped = 0;
		DOWNLOAD(&skipped, result.p, sizeof(skipped));
		Stamp after[2];
		DOWNLOAD(after, hints.p, sizeof(after));
		if (skipped && (before[0] != after[0] || before[1] != after[1]))
		{
			std::fprintf(stderr, "History step %d: a skipped path changed the bucket.\n", step);
			return 1;
		}
		before[0] = after[0];
		before[1] = after[1];
		if (skipped != expected[step])
		{
			std::fprintf(stderr, "History step %d: skipped %u, expected %u.\n", step, skipped, expected[step]);
			return 1;
		}
	}

	// Five identical paths race for an empty bucket. Any subset of
	// warps may miss, but at least one must expand. Only such paths
	// may appear in the bucket after all five decisions.
	for (int i = 1; i < 5; ++i)
	{
		states[i] = states[0];
		masks[i][0] = masks[0][0];
	}
	GPU(cudaMemcpy(nodes.p, states, sizeof(states), cudaMemcpyHostToDevice));
	GPU(cudaMemcpy(bits.p, masks, sizeof(masks), cudaMemcpyHostToDevice));
	GPU(cudaMemset(hints.p, 0, 2 * sizeof(Stamp)));
	GPU(cudaMemset(result.p, 0xff, 5 * sizeof(U)));
	++q.epoch;
	visit<<<5, 32>>>(pool, q, 0, pitch, result.p);
	GPU(cudaGetLastError());
	U deferred[5];
	Stamp published[2];
	DOWNLOAD(deferred, result.p, sizeof(deferred));
	DOWNLOAD(published, hints.p, sizeof(published));
	for (Stamp hint : published)
	{
		U slot = U(hint) & SLOT_MASK;
		if (hint && (slot >= 5 || deferred[slot]))
		{
			std::fprintf(stderr, "Invalid representative in slot %u.\n", slot);
			return 1;
		}
	}
	if (!published[0] && !published[1])
	{
		std::fprintf(stderr, "No representative for five matching paths.\n");
		return 1;
	}
	return 0;
}

// Three independent chains behind one window. A one-state tile leaves
// unconsumed prefixes on both stacks. Ten physical slots must serve 25
// expansions. A wrong slot changes the exit ID, not just the work count.
int Chains()
{
	constexpr int n = 28, pitch = 32, cap = 5, size = 2 * cap;
	Portal p[n] = {};
	V points[4 * n];
	int start[n + 1], exits[n - 1], root = 0;
	U flood[n][pitch] = {};
	for (int i = 0; i < n; ++i)
	{
		float x = float((i + 2) / 3 * 8);
		p[i] = {{{1, 0, 0}, x}, {x, 0, 0}, 2, i * 4, 4, i, i};
		points[4 * i] = {x, -1, -1};
		points[4 * i + 1] = {x, 1, -1};
		points[4 * i + 2] = {x, 1, 1};
		points[4 * i + 3] = {x, -1, 1};
		start[i] = i ? std::min(i + 2, n - 1) : 0;
		if (i)
			exits[i - 1] = i;
		for (int j = i + 3; j < n; j += 3)
			flood[i][0] |= 1u << j;
	}
	start[n] = n - 1;
	flood[0][0] = (1u << n) - 2;
	Buffer<Portal> portals;
	Buffer<V> xyz;
	Buffer<int> offsets, edges, order, proof, stack, freeSlots;
	Buffer<U> masks, bits, vis;
	Buffer<State> nodes;
	Buffer<Job> jobs;
	Buffer<Stamp> hints;
	Buffer<Cursor> cursor;
	GPU(portals.make(n, p));
	GPU(xyz.make(4 * n, points));
	GPU(offsets.make(n + 1, start));
	GPU(edges.make(n - 1, exits));
	GPU(order.make(1, &root));
	GPU(masks.make(n * pitch, flood[0]));
	GPU(nodes.make(size));
	GPU(bits.make(size * pitch));
	GPU(stack.make(size));
	GPU(freeSlots.make(size));
	GPU(vis.make(pitch));
	GPU(proof.make(n));
	GPU(jobs.make(3));
	GPU(hints.make(2));
	GPU(cudaMemset(hints.p, 0, 2 * sizeof(Stamp)));
	GPU(cudaMemset(vis.p, 0, pitch * sizeof(U)));
	GPU(cudaMemset(proof.p, 0x7f, n * sizeof(int)));
	Map m = {n, n, pitch, portals.p, xyz.p, offsets.p, edges.p, order.p, masks.p};
	Pool pool = {nodes.p, bits.p, stack.p, freeSlots.p, size};
	Cursor c = {};
	c.take = c.head = 1;
	c.dst = cap;
	GPU(cursor.make(1, &c));
	Queue q = {0, cap, 3, 0, jobs.p, nullptr, &cursor.p->counts, vis.p, proof.p, nullptr, hints.p, 0, 1};
	init<<<1, BLOCK>>>(m, pool, 0, 0, false);
	GPU(cudaGetLastError());
	for (int step = 0; step < n; ++step)
	{
		++q.epoch;
		expand<false><<<1, BLOCK>>>(m, q, pool, cursor.p);
		GPU(cudaGetLastError());
		advance<false><<<1, BLOCK>>>(m, q, pool, cursor.p);
		GPU(cudaGetLastError());
		turn<<<1, 1>>>(cursor.p, cap, TileLimits{1, 1}, 3, 0);
		GPU(cudaGetLastError());
	}
	DOWNLOAD(&c, cursor.p, sizeof(c));
	U row = 0;
	DOWNLOAD(&row, vis.p, sizeof(row));
	if (c.take || c.work != n - 3 || c.jobs != n - 1 || c.head != (n - 3) % size ||
		c.tail != c.head || row != flood[0][0])
	{
		std::fprintf(stderr, "Chain work %lld jobs %lld head %d tail %d VIS %#x.\n",
					 c.work, c.jobs, c.head, c.tail, row);
		return 1;
	}
	return 0;
}
} // namespace

int main()
{
	if (History() || Chains())
		return 1;
	std::puts("PortalFlow history and slot reuse matched.");
	return 0;
}
