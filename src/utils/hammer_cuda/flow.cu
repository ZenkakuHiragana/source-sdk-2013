#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "geometry.cuh"

namespace portal_flow
{
constexpr int BLOCK = 128, WARPS = BLOCK / 32;
struct State
{
	int row, prev, trail;
	Shape src, pass;
};
struct Link
{
	int parent, id;
};
struct Job
{
	int node, edge; // Negative encodes ~portal: a continuation was possible at expansion.
};
struct Counts
{
	int jobs, next; // reset for each tile
	int links, truncated; // retained for the entire attempt
};
struct Wave
{
	State *nodes;
	U *might;
};
using Stamp = unsigned long long;
// Each scout ticket is a soft limit on the preliminary walk ONLY.
// Rejecting even one duplicate ticket forces a complete traversal.
constexpr int SCOUT_WORDS = 4;
// Allow scouts only when the active-state budget can hold at least
// this many paths per directed portal. Tickets are not memory reservations.
constexpr int MIN_SCOUT_PATHS = 12;
// Optional examples from earlier kernel launches in this batch.
struct Window
{
	Shape src, pass;
};
struct Archive
{
	U *epoch;
	Window *windows;
	U *masks;
	int slots;
};
struct Queue
{
	int begin, stateCap, jobCap, linkCap;
	Job *jobs;
	Link *links;
	Counts *count;
	U *vis;
	int *witness;
	U *scouts;
	Stamp *examples;
	U epoch;
	Archive archive;
};
DEV bool bit(const U *row, int i)
{
	return row[i / 32] & (1u << (i & 31));
}
__global__ void init(Map m, Wave first, int begin)
{
	int i = blockIdx.x;
	int root = m.sorted[begin + i];
	if (threadIdx.x == 0)
	{
		first.nodes[i].row = i;
		first.nodes[i].prev = -1;
		first.nodes[i].trail = -1;
	}
	for (int j = threadIdx.x; j < m.words; j += blockDim.x)
		first.might[i * m.words + j] = m.flood[root * m.words + j];
}
// Only compare shapes from the same root and entry portal. For n > FIXED
// both shapes refer to that original polygon, not to the inline vertices.
DEV bool sameShape(const Shape &x, const Shape &y)
{
	if (x.n != y.n)
		return false;
	bool different = false;
	if (x.n <= FIXED && lane() < x.n)
	{
		V a = x.v[lane()], b = y.v[lane()];
		different = __float_as_uint(a.x) != __float_as_uint(b.x) ||
					__float_as_uint(a.y) != __float_as_uint(b.y) ||
					__float_as_uint(a.z) != __float_as_uint(b.z);
	}
	return !__any_sync(ALL, different);
}

DEV bool covers(const State &s, const U *mask, int words, const Shape &source, const Shape &pass, const U *other)
{
	if (!sameShape(s.src, source) || !sameShape(s.pass, pass))
		return false;
	U extra = 0;
	for (int k = lane(); k < words; k += 32)
		extra |= mask[k] & ~other[k];
	return !__any_sync(ALL, extra != 0);
}

// Just an index hint. A collision can cost an opportunity, never a bit:
// the actual test compares both polygons and the entire candidate mask.
DEV U windowSlot(const Shape &pass, int slots)
{
	U h = 0;
	if (pass.n <= FIXED && lane() < pass.n)
	{
		const V &v = pass.v[lane()];
		h = (__float_as_uint(v.x) + 33u * __float_as_uint(v.y)) ^ __float_as_uint(v.z);
	}
	// Inline shapes have at most 12 vertices, all in the low half-warp.
	for (int stride = 1; stride < 16; stride *= 2)
		h ^= __shfl_xor_sync(ALL, h, stride);
	h = __shfl_sync(ALL, h, 0);
	h ^= h >> 16;
	h *= 0x85ebca6bu;
	h ^= h >> 13;
	return __umulhi(h, U(slots));
}

DEV void copyShape(Shape &dst, const Shape &src)
{
	if (!lane())
		dst.n = src.n;
	if (src.n <= FIXED && lane() < src.n)
		dst.v[lane()] = src.v[lane()];
}

DEV bool coveredEarlier(Map m, Queue q, const State &s, const U *mask)
{
	const Archive &a = q.archive;
	if (!a.slots)
		return false;
	int index = (s.row * m.n + s.prev) * a.slots + windowSlot(s.pass, a.slots);
	U stamp = 0;
	if (!lane())
	{
		U *owner = a.epoch + index;
		stamp = cuda::atomic_ref<U, cuda::thread_scope_device>(*owner).load(cuda::memory_order_relaxed);
		if (!stamp)
			stamp = atomicCAS(owner, 0u, q.epoch);
	}
	stamp = __shfl_sync(ALL, stamp, 0);
	// Write once, and NEVER read this launch's stores. A later kernel
	// can inspect the immutable entry after the kernel boundary. Repeated
	// epoch values after wrap merely suppress a lookup. Every retry clears
	// all owners for its own batch, including any uncommitted entries.
	if (stamp == q.epoch)
		return false;
	Window &w = a.windows[index];
	U *bits = a.masks + size_t(index) * m.words;
	if (stamp)
		return covers(s, mask, m.words, w.src, w.pass, bits);
	copyShape(w.src, s.src);
	copyShape(w.pass, s.pass);
	for (int k = lane(); k < m.words; k += 32)
		bits[k] = mask[k];
	return false;
}

// Fingerprint the clipped aperture in registers. This need not be
// collision-free: a collision can only force the exhaustive pass.
DEV U scoutSlot(Poly pass)
{
	U h = 0;
	if (lane() < pass.n)
	{
		V v = pass.v;
		h = __float_as_uint(v.x) + 33u * __float_as_uint(v.y) + 1089u * __float_as_uint(v.z);
		h ^= h >> 16;
		h *= 0x85ebca6bu + 2u * lane();
	}
	for (int stride = 1; stride < 32; stride *= 2)
		h ^= __shfl_xor_sync(ALL, h, stride);
	return __umulhi(h * 0x9e3779b9u, U(32 * SCOUT_WORDS));
}

// Immutable input states, one atomic exchange per warp. Each discard
// depends on an earlier exchange in this tile and in this same slot.
// The chain ends at a representative or an earlier, completed tile.
// Never merge masks or transfer a witness from another path.
DEV bool covered(Map m, Queue q, Wave wave, int i, const U *mask)
{
	const State &s = wave.nodes[i];
	U salt = U(s.row * m.n + s.prev) * 0x9e3779b9u;
	U key = (windowSlot(s.pass, 0x7fffffff) ^ salt) * 0x85ebca6bu;
	key ^= key >> 16;
	Stamp *slot = q.examples + __umulhi(key, U(4 * m.n));
	int prev = -1;
	if (!lane())
	{
		Stamp old = atomicExch(slot, (Stamp(q.epoch) << 32) | U(i));
		if (U(old >> 32) == q.epoch)
			prev = int(U(old));
	}
	prev = pick(prev, 0);
	if (prev >= 0)
	{
		const State &a = wave.nodes[prev];
		if (a.row == s.row && a.prev == s.prev &&
			covers(s, mask, m.words, a.src, a.pass, wave.might + prev * m.words))
			return true;
	}
	return coveredEarlier(m, q, s, mask);
}

__global__ void expand(Map m, Queue q, Wave wave, int count)
{
	int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
	if (i >= count)
		return;
	const State &s = wave.nodes[i];
	int leaf = m.portals[s.prev < 0 ? m.sorted[q.begin + s.row] : s.prev].target;
	const U *mask = wave.might + i * m.words;
	// Only one scout per (row, entry, aperture ticket) can be queued.
	if (!q.scouts && s.prev >= 0 && covered(m, q, wave, i, mask))
		return;

	// No kernel writes vis during expand. Share the difference between
	// this state's candidate set and the visible set across all its exits.
	// Each lane can keep one nonempty word. On a collision or a dense
	// difference, leave the full test to advance as before.
	const U *seen = q.vis + s.row * m.words;
	U pending = 0;
	int word = -1;
	if (!q.scouts)
	{
		for (int j = lane(); j < m.words; j += 32)
		{
			U live = mask[j] & ~seen[j];
			if (live)
				word = pending ? -2 : j;
			pending |= live;
		}
	}
	U sparse = ballot(pending != 0);
	if (!q.scouts && !sparse)
		return;
	bool compact = sparse && __popc(sparse) <= 8 && !__any_sync(ALL, word == -2);
	for (int start = m.start[leaf]; start < m.start[leaf + 1]; start += 32)
	{
		int pos = start + lane(), id = pos < m.start[leaf + 1] ? m.edges[pos] : -1;
		U todo = ballot(id >= 0 && bit(mask, id));
		if (!todo)
			continue;
		bool more = false;
		if (compact)
		{
			U bits = 0;
			for (U cur = sparse; cur; cur &= cur - 1)
			{
				int k = __ffs(cur) - 1;
				int j = pick(word, k);
				U need = __shfl_sync(ALL, pending, k);
				if (todo & (1u << lane()))
					bits |= m.flood[id * m.words + j] & need;
			}
			more = bits != 0;
			// No continuation is not enough: an unseen exit is itself
			// a target. It still needs a clip and a witness.
			todo = ballot((todo & (1u << lane())) && (more || !bit(seen, id)));
			if (!todo)
				continue;
		}
		int base = 0;
		if (lane() == 0)
			base = atomicAdd(&q.count->jobs, __popc(todo));
		base = pick(base, 0);
		// Stop this warp on overflow as well as flagging it to the host via
		// count->jobs. At most one further reservation per warp can race this
		// check; even the largest permitted input cannot wrap the counter.
		if (base >= q.jobCap)
			return;
		int idx = base + __popc(todo & ((1u << lane()) - 1u));
		if ((todo & (1u << lane())) && idx < q.jobCap)
			q.jobs[idx] = {i, more ? ~id : id};
	}
}
DEV U visible(U &word)
{
	// Acquire no payload: this word alone is the monotone pruning bound.
	// A read-modify-write on every word would serialize unrelated branches.
	return cuda::atomic_ref<U, cuda::thread_scope_device>(word).load(cuda::memory_order_relaxed);
}
// q.vis is monotone. Reading an older value only causes redundant work.
// Warp decisions use votes and lane-0 broadcasts, never a racy per-lane exit.
DEV void traceJob(Map m, Queue q, Wave in, Wave out, Job job, V *tmp)
{
	const State &s = in.nodes[job.node];
	bool more = job.edge < 0;
	int id = more ? ~job.edge : job.edge, row = s.row;
	int root = m.sorted[q.begin + row];
	const U *incoming = in.might + job.node * m.words;
	const U *test = m.flood + id * m.words;
	U *vis = q.vis + row * m.words;
	// A positive from expand may be stale, but only adds work.
	if (!more)
	{
		U todo = 0;
		for (int j = lane(); j < m.words; j += 32)
			todo |= (incoming[j] & test[j]) & ~visible(vis[j]);
		more = __any_sync(ALL, todo != 0);
	}
	U mark = 1u << (id & 31);
	if (!more)
	{
		int done = 0;
		if (lane() == 0)
			done = (visible(vis[id / 32]) & mark) != 0;
		if (pick(done, 0))
			return;
	}
	Poly source, target;
	if (!clip(m, root, s.prev, id, s.src, s.pass, source, target, tmp))
		return;
	U ticket = more && q.scouts ? scoutSlot(target) : 0;
	int next = -1;
	if (lane() == 0)
	{
		// A witness contains the path prefix from the first unresolved lower
		// rank through the predecessor. -1 means no provisional edge was used.
		atomicMin(q.witness + row * m.n + id, s.trail);
		cuda::atomic_ref<U, cuda::thread_scope_device>(vis[id / 32])
			.fetch_or(mark, cuda::memory_order_relaxed);
		// Only successful clips set bits, with the usual path witnesses.
		bool queue = more;
		if (more && q.scouts)
		{
			U *word = q.scouts + (row * m.n + id) * SCOUT_WORDS + ticket / 32;
			U bit = 1u << (ticket & 31);
			queue = !(atomicOr(word, bit) & bit);
			if (!queue)
				atomicExch(&q.count->truncated, 1);
		}
		if (queue)
		{
			next = atomicAdd(&q.count->next, 1);
			if (next < q.stateCap)
			{
				State &child = out.nodes[next];
				child.row = row;
				child.prev = id;
				int rank = m.portals[id].rank;
				child.trail = -1;
				if (s.trail >= 0 || (rank >= q.begin && rank < q.begin + row))
				{
					int link = atomicAdd(&q.count->links, 1);
					if (link < q.linkCap)
					{
						q.links[link] = {s.trail, id};
						child.trail = link;
					}
				}
			}
		}
	}
	next = pick(next, 0);
	if (next < 0 || next >= q.stateCap)
		return;
	State &child = out.nodes[next];
	save(child.src, source);
	save(child.pass, target);
	for (int j = lane(); j < m.words; j += 32)
		out.might[next * m.words + j] = incoming[j] & test[j];
}
__global__ void advance(Map m, Queue q, Wave in, Wave out)
{
	__shared__ V tmp[WARPS][FIXED];
	// The preceding expand kernel is complete. The host checks all counts
	// after this launch and retries the whole batch on either overflow.
	int jobs = q.count->jobs;
	if (jobs > q.jobCap)
		return;
	int idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
	for (; idx < jobs; idx += gridDim.x * WARPS)
		traceJob(m, q, in, out, q.jobs[idx], tmp[threadIdx.x / 32]);
}
template <class T> struct Buffer
{
	Buffer() = default;
	Buffer(const Buffer &) = delete;
	Buffer &operator=(const Buffer &) = delete;
	T *p = nullptr;
	~Buffer() { clear(); }
	void clear()
	{
		if (p)
			cudaFree(p);
		p = nullptr;
	}
	cudaError_t make(size_t n, const T *src = nullptr)
	{
		cudaError_t rc = cudaMalloc(&p, n * sizeof(T));
		if (rc != cudaSuccess || !src)
			return rc;
		return cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice);
	}
};
#define GPU(x)                                                                                               \
	do                                                                                                       \
	{                                                                                                        \
		cudaError_t err = (x);                                                                               \
		if (err != cudaSuccess)                                                                              \
		{                                                                                                    \
			fprintf(stderr, "PortalFlow: %s: %s\n", #x, cudaGetErrorString(err));                            \
			return int(err);                                                                                 \
		}                                                                                                    \
	} while (0)
#define DOWNLOAD(h, d, bytes) GPU(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost))

// For a committed root, every successful path must intersect all the earlier
// portals' final masks. For an unresolved prefix we used their flood supersets.
// Check one complete witness for EACH set bit, not just the last transition.
// If any fails, the row is uncommitted and must be replayed with tighter masks.
static bool prove(const Map &m, const U *vis, int begin, int rank, const U *row, const int *witness,
				  const std::vector<Link> &links)
{
	for (int j = 0; j < m.n; ++j)
	{
		if (!(row[j / 32] & (1u << (j & 31))))
			continue;
		int last = witness[j];
		for (int k = last; k >= 0; k = links[k].parent)
		{
			if (size_t(k) >= links.size())
				return false;
			int q = links[k].id, r = m.portals[q].rank;
			if (r < begin || r >= rank)
				continue;
			const U *confirmed = vis + q * m.words;
			if (!(confirmed[j / 32] & (1u << (j & 31))))
				return false;
			for (int t = last; t != k; t = links[t].parent)
			{
				int v = links[t].id;
				if (!(confirmed[v / 32] & (1u << (v & 31))))
					return false;
			}
		}
	}
	return true;
}
__global__ void commitRows(Map m, U *flood, const U *output, int begin)
{
	int root = m.sorted[begin + blockIdx.x];
	for (int j = threadIdx.x; j < m.words; j += blockDim.x)
		flood[root * m.words + j] = output[blockIdx.x * m.words + j];
}
static int run(Map m, U *vis, Stats &stats, Progress progress)
{
	const int n = m.n, w = m.words;
	// One polygon per warp; the bit mask uses one spare lane.
	for (int i = 0; i < n; ++i)
		if (m.portals[i].count < 3 || m.portals[i].count > 31)
			return -2;
	const int width = std::min(n, 32);
	size_t freeBytes, totalBytes;
	GPU(cudaMemGetInfo(&freeBytes, &totalBytes));
	// Two frontiers plus transient transitions and proof paths. Leave half of
	// available memory for other users. cudaMalloc failure also selects CPU.
	const size_t exampleCount = size_t(4) * n;
	const size_t persistent = (size_t(n) * w + size_t(width) * ((1 + SCOUT_WORDS) * n + w)) * sizeof(U)
							  + exampleCount * sizeof(Stamp);
	const size_t perState = 2 * (sizeof(State) + w * sizeof(U)) + 8 * sizeof(Job) + 16 * sizeof(Link);
	if (freeBytes / 2 <= persistent)
		return -1;
	int cap = int(std::min<size_t>(262144, (freeBytes / 2 - persistent) / perState));
	if (cap < 4096)
		return -1;
	int jobCap = cap * 8, linkCap = cap * 16;
	Buffer<Portal> p;
	Buffer<V> xyz;
	Buffer<int> start, edges, order, witness;
	Buffer<U> flood, output, masks, scouts;
	Buffer<State> nodes;
	Buffer<Job> jobs;
	Buffer<Link> links;
	Buffer<Counts> counts;
	Buffer<Stamp> examples;
	GPU(examples.make(exampleCount));
	GPU(cudaMemset(examples.p, 0, exampleCount * sizeof(Stamp)));
	U epoch = 0;
	GPU(p.make(n, m.portals));
	GPU(xyz.make(m.portals[n - 1].start + m.portals[n - 1].count, m.vertices));
	GPU(start.make(m.leaves + 1, m.start));
	GPU(edges.make(n, m.edges));
	GPU(order.make(n, m.sorted));
	GPU(flood.make(size_t(w) * n, m.flood));
	GPU(output.make(size_t(width) * w));
	GPU(witness.make(size_t(width) * n));
	// Do not try the optional pass on small queues. The combined live
	// state limit is still cap; overflow retries, even during scouting.
	bool scout = cap / MIN_SCOUT_PATHS >= n;
	if (scout)
		GPU(scouts.make(size_t(width) * n * SCOUT_WORDS));
	GPU(nodes.make(size_t(2) * cap));
	GPU(masks.make(size_t(2) * cap * w));
	GPU(jobs.make(jobCap));
	GPU(links.make(linkCap));
	GPU(counts.make(1));

	// Keep both working frontiers unchanged. Only use space left inside
	// the existing memory budget, up to 64 MiB for complete rows.
	const size_t slack = freeBytes / 2 - persistent - perState * cap;
	const size_t rowBytes = size_t(n) * (sizeof(Window) + (w + 1) * sizeof(U));
	constexpr int choices = 8;
	int rows = int(std::min<size_t>(choices * width, std::min<size_t>(64u << 20, slack) / rowBytes));
	Buffer<Window> windows;
	Buffer<U> owner, archived;
	if (rows)
	{
		const size_t entries = size_t(rows) * n;
		cudaError_t rc = windows.make(entries);
		if (rc == cudaSuccess)
			rc = owner.make(entries);
		if (rc == cudaSuccess)
			rc = archived.make(entries * w);
		// This table is optional. A transient allocation failure must not
		// discard the already allocated GPU solver and restart on the CPU.
		if (rc == cudaErrorMemoryAllocation)
		{
			cudaError_t last = cudaGetLastError();
			if (last != cudaErrorMemoryAllocation)
				GPU(last);
			windows.clear();
			owner.clear();
			archived.clear();
			rows = 0;
		}
		else
			GPU(rc);
	}
	fprintf(stderr, "PortalFlow: prior tile archive: %d rows, %.1f MiB.\n", rows, rows * rowBytes / 1048576.0);
	Map d = {n, m.leaves, w, p.p, xyz.p, start.p, edges.p, order.p, flood.p};
	std::vector<U> results(size_t(width) * w);
	std::vector<int> proofs(size_t(width) * n);
	std::vector<Link> history;
	const int tile = std::max(1, cap / 32);
	int begin = 0, batch = width;
	int printAt = 0;
	while (begin < n)
	{
		if (progress && begin >= printAt)
		{
			progress(begin, n);
			printAt = begin + std::max(1, n / 50);
		}
		batch = std::min(batch, n - begin);
		Queue q = {begin, cap, jobCap, linkCap, jobs.p, links.p, counts.p, output.p, witness.p,
				   scout ? scouts.p : nullptr, examples.p, 0,
				   {owner.p, windows.p, archived.p, std::min(choices, rows / batch)}};
		if (q.archive.slots)
			GPU(cudaMemset(owner.p, 0, size_t(q.archive.slots) * batch * n * sizeof(U)));
		Wave in = {nodes.p, masks.p}, out = {nodes.p + cap, masks.p + size_t(cap) * w};
		GPU(cudaMemset(output.p, 0, batch * w * sizeof(U)));
		if (q.scouts)
			GPU(cudaMemset(q.scouts, 0, size_t(batch) * n * SCOUT_WORDS * sizeof(U)));
		GPU(cudaMemset(witness.p, 0x7f, batch * n * sizeof(int)));
		GPU(cudaMemset(counts.p, 0, sizeof(Counts)));
		init<<<batch, BLOCK>>>(d, in, begin);
		GPU(cudaGetLastError());
		++stats.batches;
		Counts c = {};
		bool retry = false;
		int active = batch, peak = 0, pending = 0;
		while (active || pending || q.scouts)
		{
			if (!active && pending)
			{
				std::swap(in,out);
				std::swap(active,pending);
			}
			if (!active)
			{
				// If no successful child was withheld anywhere in the batch,
				// this was already an exhaustive traversal. Still prove each row.
				if (!c.truncated)
					break;
				// Otherwise scouting is only a lower bound. Start
				// the complete traversal from every root, retaining the visible
				// bits, witnesses and links, NOT coverage of partial subtrees.
				// The intra-tile table is invalidated by the next epoch.
				q.scouts = nullptr;
				if (q.archive.slots)
					GPU(cudaMemset(owner.p, 0, size_t(q.archive.slots) * batch * n * sizeof(U)));
				init<<<batch, BLOCK>>>(d, in, begin);
				GPU(cudaGetLastError());
				active = batch;
			}
			// Both waves can have a waiting prefix. Read a tile from the
			// top of in, then append children ABOVE the prefix in out.
			// Swap the buffers and the corresponding sizes; neither prefix
			// moves. Scouts always consume a whole wave, leaving no prefix.
			const int fullTile = batch == 1 ? tile : 2 * tile;
			int take = q.scouts ? active : std::min(active, fullTile);
			int waiting = active - take;
			Wave top = {in.nodes + waiting, in.might + size_t(waiting) * w};
			peak = std::max(peak, active + pending);
			stats.largest = std::max(stats.largest, active + pending);
			stats.work += take;
			GPU(cudaMemset(counts.p, 0, sizeof(int) * 2));
			if (!++epoch)
			{
				GPU(cudaMemset(examples.p, 0, exampleCount * sizeof(Stamp)));
				++epoch;
			}
			q.epoch = epoch;
			expand<<<(take + WARPS - 1) / WARPS, BLOCK>>>(d, q, top, take);
			GPU(cudaGetLastError());
			Wave dst = {out.nodes + pending, out.might + size_t(pending) * w};
			// Keep the old *combined* limit, including both untouched
			// prefixes. Lost jobs or links retry the entire batch.
			q.stateCap = cap - pending - waiting;
			const int workers = std::min(take * 4, 16384);
			advance<<<(workers + WARPS - 1) / WARPS, BLOCK>>>(d, q, top, dst);
			GPU(cudaGetLastError());
			DOWNLOAD(&c, counts.p, sizeof(c));
			if (c.jobs <= jobCap)
				stats.jobs += c.jobs;
			if (c.jobs > jobCap || c.next > q.stateCap || c.links > linkCap)
			{
				retry = true;
				break;
			}
			active = pending + c.next;
			pending = waiting;
			std::swap(in,out);
		}
		if (retry)
		{
			++stats.overflow;
			if (batch == 1 && scout)
			{
				// Discard this whole attempt. Do not let an optional pass
				// turn an otherwise solvable single row into a CPU fallback.
				scout = false;
				continue;
			}
			if (batch == 1)
			{
				fprintf(stderr, "Single overflow rank=%d jobs=%d next=%d links=%d active=%d\n", begin, c.jobs,
						c.next, c.links, active + pending);
				return -3;
			}
			batch = (batch + 1) / 2;
			continue;
		}
		DOWNLOAD(results.data(), output.p, batch * w * sizeof(U));
		DOWNLOAD(proofs.data(), witness.p, batch * n * sizeof(int));
		history.resize(c.links);
		if (c.links)
			DOWNLOAD(history.data(), links.p, c.links * sizeof(Link));
		int accepted = 0;
		for (; accepted < batch; ++accepted)
		{
			int root = m.sorted[begin + accepted];
			const U *row = results.data() + w * accepted;
			if (!prove(m, vis, begin, begin + accepted, row, proofs.data() + accepted * n, history))
				break;
			std::copy_n(row, w, vis + w * root);
		}
		// The first root of every batch has no speculative dependencies.
		if (!accepted)
			return -5;
		commitRows<<<accepted,BLOCK>>>(d, flood.p, output.p, begin);
		GPU(cudaGetLastError());
		begin += accepted;
		if (accepted < batch)
		{
			++stats.replay;
			batch = std::max(1, batch / 2);
		}
		// A tiled stack peak understates breadth. Leave headroom for
		// the next group instead of immediately undoing a capacity split.
		else if (batch < width && (batch != 1 || peak <= tile) && peak < cap / 8 && c.links < linkCap / 3)
			batch = std::min(width, batch * 2);
	}
	if (progress)
		progress(n, n);
	return 0;
}
extern "C" __declspec(dllexport) int RunFlowV1(Map m, U *vis, Stats *stats, Progress progress)
{
	try
	{
		return run(m, vis, *stats, progress);
	}
	catch (...)
	{
		return -6;
	}
}
} // namespace portal_flow
