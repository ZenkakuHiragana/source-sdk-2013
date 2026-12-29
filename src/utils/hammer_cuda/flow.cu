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
// A warp visits one 128-byte band at a time. MAX_PORTALS in vis.h
// counts both orientations. At most 64 bands cover all 65536 bits.
using Bands = unsigned long long;
constexpr int BAND_BITS = 32 * 32;
constexpr int BAND_COUNT = 8 * sizeof(Bands);

// For short rows the straight scan was at least as fast as tracking
// nonempty bands. Select the traversal once per map, never per lane.
constexpr int DENSE_WORDS = 8 * 32;
static_assert(BAND_COUNT * BAND_BITS >= 65536, "Not enough bands for MAX_PORTALS");

template <bool Wide> struct RowScan
{
	Bands bands;
	int word, words;

	DEV RowScan(Bands present, int pitch) : bands(present), word(lane()), words(pitch) {}
	DEV bool more() const { return Wide ? bands != 0 : word < words; }
	DEV int take()
	{
		if constexpr (Wide)
		{
			int j = (__ffsll(bands) - 1) * 32 + lane();
			bands &= bands - 1;
			return j;
		}
		int j = word;
		word += 32;
		return j;
	}
};

struct State
{
	// Absent bands are logically zero. Their storage may still hold
	// an unrelated path from a previous use of this frontier slot.
	Bands bands;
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
// On wide tables spend more tickets per aperture. Give
// distinct windows more chances before paying for exhaustive retries.
__host__ __device__ constexpr int scoutWords(bool wide) { return wide ? 16 : 4; }
// Allow scouts only when the active-state budget can hold at least
// this many paths per directed portal. Tickets are not memory reservations.
constexpr int MIN_SCOUT_PATHS = 12;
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
	int slots;
	Wave prior; // Previous input tile. Valid only until this expand finishes.
};
DEV bool bit(const U *row, int i)
{
	return row[i / 32] & (1u << (i & 31));
}
__global__ void init(Map m, Wave first, int begin, U ready)
{
	int i = blockIdx.x;
	int root = m.sorted[begin + i];
	if (threadIdx.x == 0)
	{
		// Root rows are initialized in full, including pitch padding.
		first.nodes[i].bands = ~Bands(0) >> (BAND_COUNT - m.words / 32);
		first.nodes[i].row = i;
		first.nodes[i].prev = -1;
		first.nodes[i].trail = -1;
	}
	for (int j = threadIdx.x; j < m.words; j += blockDim.x)
		first.might[i * m.words + j] = (ready & (1u << i)) ? 0 : m.flood[root * m.words + j];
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

template <bool Wide>
DEV bool covers(const State &s, const U *mask, int words, const Shape &source, const Shape &pass, const U *other)
{
	if (!sameShape(s.src, source) || !sameShape(s.pass, pass))
		return false;
	U extra = 0;
	for (RowScan<Wide> scan(Wide ? s.bands : 0, words); scan.more();)
	{
		int k = scan.take();
		extra |= mask[k] & ~other[k];
	}
	return !__any_sync(ALL, extra != 0);
}

// Just an index hint. A collision can cost an opportunity, never a bit:
// the actual test compares both polygons and the entire candidate mask.
DEV U windowKey(const State &s)
{
	// Hash both ordered polygons together. On axis-aligned rectangles
	// a simple XOR of coordinates can cancel every corner in pairs.
	static_assert(FIXED <= 16, "Half a warp per polygon");
	const Shape &poly = lane() < 16 ? s.src : s.pass;
	int k = lane() & 15;
	U h = 0;
	if (poly.n <= FIXED && k < poly.n)
	{
		V v = poly.v[k];
		h = __float_as_uint(v.x) + 33u * __float_as_uint(v.y) + 1089u * __float_as_uint(v.z);
		h = (h ^ (h >> 16)) * (0x85ebca6bu + 2u * lane());
	}
	for (int stride = 1; stride < 32; stride *= 2)
		h ^= __shfl_xor_sync(ALL, h, stride);
	return h;
}

// Scouting only. Use finer cells on wide maps to give different
// openings priority over many nearly identical paths. Bound even
// non-finite coordinates before converting to a signed integer.
DEV U scoutCell(float x, bool wide)
{
	return U(__float2int_rn(fmaxf(-32768.f, fminf(x * (wide ? 1.f / 8 : 1.f / 64), 32768.f))));
}

// Two bits per cell. Union ignores vertex order and repeated cells.
// Neither the grid nor the ticket decides visibility. A collision
// defers work to the exhaustive pass with original, unsnapped vertices.
DEV U scoutSlot(Poly pass, bool wide)
{
	U cells = 0;
	if (lane() < pass.n)
	{
		U x = scoutCell(pass.v.x, wide);
		U y = scoutCell(pass.v.y, wide);
		U z = scoutCell(pass.v.z, wide);
		U h = x * 0x9e3779b9u + y * 0x85ebca6bu + z * 0xc2b2ae35u;
		h = (h ^ (h >> 16)) * 0x85ebca6bu;
		cells = (1u << (h >> 27)) | (1u << (h & 31));
	}
	for (int stride = 1; stride < 32; stride *= 2)
		cells |= __shfl_xor_sync(ALL, cells, stride);
	return __umulhi((cells ^ (cells >> 16)) * 0x9e3779b9u, U(32 * scoutWords(wide)));
}

// A hint must name a state in this tile, or the immediately preceding
// expansion in this same traversal. Both inputs are still immutable: the
// next advance (which can overwrite the old input) has not launched yet.
// Compare the actual row, entry, polygons and mask, not just the hash.
template <bool Wide>
DEV bool represented(Map m, const State &s, const U *mask, Wave wave, int index)
{
	const State &a = wave.nodes[index];
	// Read only bands present in both. A conservative extra band
	// may veto this optimization but can never cover a missing bit.
	return a.row == s.row && a.prev == s.prev && (!Wide || !(s.bands & ~a.bands)) &&
		   covers<Wide>(s, mask, m.words, a.src, a.pass, wave.might + size_t(index) * m.words);
}

template <bool Wide>
DEV bool covered(Map m, Queue q, Wave wave, int i, const U *mask)
{
	const State &s = wave.nodes[i];
	U salt = U(s.row * m.n + s.prev) * 0x9e3779b9u;
	U key = (windowKey(s) ^ salt) * 0x85ebca6bu;
	key ^= key >> 16;
	int index = __umulhi(key, U(q.slots));
	Stamp *slot = q.examples + index + (q.epoch & 1u) * q.slots;
	int same = -1, prior = -1;
	if (!lane())
	{
		// Each discard depends on an earlier exchange in the same slot
		// or an earlier tile. These chains always end at a representative.
		Stamp old = atomicExch(slot, (Stamp(q.epoch) << 32) | U(i));
		if (U(old >> 32) == q.epoch)
			same = int(U(old));
		if (q.prior.nodes)
		{
			Stamp last = q.examples[index + ((q.epoch & 1u) ^ 1u) * q.slots];
			if (U(last >> 32) == q.epoch - 1)
				prior = int(U(last));
		}
	}
	same = pick(same, 0);
	prior = pick(prior, 0);
	return (same >= 0 && represented<Wide>(m, s, mask, wave, same)) ||
		   (prior >= 0 && represented<Wide>(m, s, mask, q.prior, prior));
}

// The two frontier buffers share one allocation. Offsets count states,
// not bytes; a pending prefix in either half must never move.
struct Cursor
{
	Counts counts;
	int top, dst, prior; // First input, first free output, last input (-1 if absent).
	int take, waiting, pending; // Tile size and the two untouched prefixes.
	int peak;
	long long work, jobs;
};

DEV Wave slice(Wave base, int offset, int pitch)
{
	return {base.nodes + offset, base.might + size_t(offset) * pitch};
}

template <bool Wide>
DEV void expandOne(Map m, Queue q, Wave wave, int i)
{
	const State &s = wave.nodes[i];
	int leaf = m.portals[s.prev < 0 ? m.sorted[q.begin + s.row] : s.prev].target;
	const U *mask = wave.might + i * m.words;
	if (!q.scouts && s.prev >= 0 && covered<Wide>(m, q, wave, i, mask))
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
		for (RowScan<Wide> scan(Wide ? s.bands : 0, m.words); scan.more();)
		{
			int j = scan.take();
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
		// Check the tag before indexing even one word of a reused row.
		U todo = ballot(id >= 0 && (!Wide || (s.bands & (Bands(1) << (id / BAND_BITS)))) &&
						bit(mask, id));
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
		// Stop this warp on overflow as well as flagging it to turn() via
		// count->jobs. At most one further reservation per warp can race this
		// check; even the largest permitted input cannot wrap the counter.
		if (base >= q.jobCap)
			return;
		int idx = base + __popc(todo & ((1u << lane()) - 1u));
		if ((todo & (1u << lane())) && idx < q.jobCap)
			q.jobs[idx] = {i, more ? ~id : id};
	}
}
template <bool Wide>
__global__ void expand(Map m, Queue q, Wave base, const Cursor *c)
{
	int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
	int take = c->take;
	if (i >= take)
		return;
	Wave in = slice(base, c->top, m.words);
	// Epoch 1 follows a table clear. No index may refer across it.
	if (q.epoch != 1 && c->prior >= 0)
		q.prior = slice(base, c->prior, m.words);
	for (; i < take; i += gridDim.x * WARPS)
		expandOne<Wide>(m, q, in, i);
}

DEV U visible(U &word)
{
	// Acquire no payload: this word alone is the monotone pruning bound.
	// A read-modify-write on every word would serialize unrelated branches.
	return cuda::atomic_ref<U, cuda::thread_scope_device>(word).load(cuda::memory_order_relaxed);
}
// q.vis is monotone. Reading an older value only causes redundant work.
// Warp decisions use votes and lane-0 broadcasts, never a racy per-lane exit.
template <bool Wide>
DEV void traceJob(Map m, Queue q, Wave in, Wave out, Job job, V *tmp)
{
	const State &s = in.nodes[job.node];
	bool more = job.edge < 0;
	int id = more ? ~job.edge : job.edge, row = s.row;
	int root = m.sorted[q.begin + row];
	const U *incoming = in.might + job.node * m.words;
	const U *test = m.flood + id * m.words;
	U *vis = q.vis + row * m.words;
	// Clipping reads only immutable input and warp-local scratch. A
	// rejected exit needs no visibility scan. For a survivor, a later
	// read of the monotone visible set can only drop redundant work.
	Poly source, target;
	if (!clip(m, root, s.prev, id, s.src, s.pass, source, target, tmp))
		return;
	// A positive from expand may be stale, but only adds work.
	if (!more)
	{
		U todo = 0;
		for (RowScan<Wide> scan(Wide ? s.bands : 0, m.words); scan.more();)
		{
			int j = scan.take();
			todo |= (incoming[j] & test[j]) & ~visible(vis[j]);
		}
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
	U ticket = more && q.scouts ? scoutSlot(target, Wide) : 0;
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
			// Only one scout per (row, entry, aperture ticket).
			U *word = q.scouts + (row * m.n + id) * scoutWords(Wide) + ticket / 32;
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
	// Intersecting cannot revive a zero bit. One warp owns this
	// child, and expand cannot see it until after the kernel boundary.
	Bands kept = 0;
	for (RowScan<Wide> scan(Wide ? s.bands : 0, m.words); scan.more();)
	{
		int j = scan.take();
		U word = incoming[j] & test[j];
		if (Wide && __any_sync(ALL, word != 0))
			kept |= Bands(1) << (j / 32);
		out.might[next * m.words + j] = word;
	}
	if (Wide && !lane())
		child.bands = kept;
}
template <bool Wide>
__global__ void advance(Map m, Queue q, Wave base, const Cursor *c)
{
	__shared__ V tmp[WARPS][FIXED];
	// expand has finished building this tile's jobs. The previous tile's
	// input can now be overwritten, but neither waiting prefix can.
	int idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
	int jobs = q.count->jobs;
	if (idx >= jobs || jobs > q.jobCap || c->take <= 0)
		return;
	Wave in = slice(base, c->top, m.words);
	Wave out = slice(base, c->dst, m.words);
	q.stateCap -= c->pending + c->waiting;
	for (; idx < jobs; idx += gridDim.x * WARPS)
		traceJob<Wide>(m, q, in, out, q.jobs[idx], tmp[threadIdx.x / 32]);
}

// Equal bounds give scouts a whole wave and single-root retries their
// original narrow tile. Only multi-root exhaustive passes vary the width.
struct TileLimits
{
	int lower, upper;
};

// One thread, ordered after every writer. take == 0 means this pass is
// finished; take < 0 invalidates the whole attempt. Both are sticky.
__global__ void turn(Cursor *c, int cap, TileLimits limit, int jobCap, int linkCap)
{
	if (c->take <= 0)
		return;
	Counts &n = c->counts;
	c->work += c->take;
	if (n.jobs <= jobCap)
		c->jobs += n.jobs;
	if (n.jobs > jobCap || n.next > cap - c->pending - c->waiting || n.links > linkCap)
	{
		c->take = -c->take;
		return;
	}

	// Swap roles, not data. Children extend the output prefix; the
	// untouched input prefix becomes the next output prefix.
	int src = c->dst - c->pending;
	int dst = c->top - c->waiting;
	int active = c->pending + n.next;
	int pending = c->waiting;
	if (!active)
	{
		// No children or older work in the destination half. Resume
		// the unconsumed part of this input, without switching halves.
		src = dst;
		dst = c->dst;
		active = pending;
		pending = 0;
	}
	c->prior = c->top;
	c->peak = max(c->peak, active + pending);
	// A broad frontier lets more equivalent paths meet in the same
	// expansion. Throttle it as the two retained prefixes grow. This
	// is a scheduling hint, not a bound on the number of children:
	// keep the overflow checks and retry even for the narrowest tile.
	const int freeStates = cap - active - pending;
	const int tile = min(limit.upper, max(limit.lower, freeStates / 3));
	c->take = min(active, tile);
	c->waiting = active - c->take;
	c->pending = pending;
	c->top = src + c->waiting;
	c->dst = dst + pending;
	// The next tile needs fresh counters, but preserve path links and
	// the lost-ticket flag even across the end of the scout pass.
	n.jobs = n.next = 0;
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
	// Align device rows to a warp. Padding is always zero, never a
	// portal, and never part of a host row, proof or cache entry.
	if (w <= 0 || w > 32 * BAND_COUNT || n <= 0 || n > w * 32)
		return -2;
	const int pitch = (w + 31) & ~31;
	const bool wide = w > DENSE_WORDS;
	// A map beyond the maximum scout budget cannot use tickets.
	constexpr int maxStates = 262144;
	const int scoutSize = n <= maxStates / MIN_SCOUT_PATHS ? scoutWords(wide) : 0;
	// One polygon per warp; the bit mask uses one spare lane.
	for (int i = 0; i < n; ++i)
		if (m.portals[i].count < 3 || m.portals[i].count > 31)
			return -2;
	// One bit per speculative root, including proofs held across retries.
	constexpr int readyBits = sizeof(U) * 8;
	static_assert(readyBits == 32, "ready mask requires 32-bit unsigned");
	const int width = std::min(n, readyBits);
	size_t freeBytes, totalBytes;
	GPU(cudaMemGetInfo(&freeBytes, &totalBytes));
	// Two frontiers plus transient transitions and proof paths. Leave half of
	// available memory for other users. cudaMalloc failure also selects CPU.
	// Reserve at least the old example-table budget before sizing the
	// working queues. Spend only spare bytes on additional hint slots.
	const size_t minimumSlots = size_t(2) * n;
	const size_t persistent = (size_t(n) * pitch + size_t(width) * ((1 + scoutSize) * n + pitch)) * sizeof(U)
							  + 2 * minimumSlots * sizeof(Stamp);
	const size_t perState = 2 * (sizeof(State) + pitch * sizeof(U)) + 8 * sizeof(Job) + 16 * sizeof(Link);
	if (freeBytes / 2 <= persistent)
		return -1;
	int cap = int(std::min<size_t>(maxStates, (freeBytes / 2 - persistent) / perState));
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
	Buffer<Cursor> cursor;
	Buffer<Stamp> examples;
	const size_t spare = freeBytes / 2 - persistent - perState * cap;
	const size_t slots = std::min(size_t(16) * n, minimumSlots + spare / (2 * sizeof(Stamp)));
	const size_t exampleCount = 2 * slots;
	GPU(examples.make(exampleCount));
	GPU(cudaMemset(examples.p, 0, exampleCount * sizeof(Stamp)));
	U epoch = 0;
	GPU(p.make(n, m.portals));
	GPU(xyz.make(m.portals[n - 1].start + m.portals[n - 1].count, m.vertices));
	GPU(start.make(m.leaves + 1, m.start));
	GPU(edges.make(n, m.edges));
	GPU(order.make(n, m.sorted));
	GPU(flood.make(size_t(pitch) * n));
	GPU(cudaMemset(flood.p, 0, size_t(pitch) * n * sizeof(U)));
	GPU(cudaMemcpy2D(flood.p, pitch * sizeof(U), m.flood, w * sizeof(U), w * sizeof(U), n, cudaMemcpyHostToDevice));
	GPU(output.make(size_t(width) * pitch));
	GPU(witness.make(size_t(width) * n));
	// Do not try the optional pass on small queues. The combined live
	// state limit is still cap; overflow retries, even during scouting.
	bool scout = cap / MIN_SCOUT_PATHS >= n;
	if (scout)
		GPU(scouts.make(size_t(width) * n * scoutSize));
	GPU(nodes.make(size_t(2) * cap));
	GPU(masks.make(size_t(2) * cap * pitch));
	GPU(jobs.make(jobCap));
	GPU(links.make(linkCap));
	GPU(cursor.make(1));

	fprintf(stderr, "PortalFlow: %d hint slots per tile, %.1f MiB.\n", int(slots),
			exampleCount * sizeof(Stamp) / 1048576.0);
	Map d = {n, m.leaves, pitch, p.p, xyz.p, start.p, edges.p, order.p, flood.p};
	std::vector<U> results(size_t(width) * w);
	std::vector<int> proofs(size_t(width) * n);
	std::vector<Link> history;
	const int singleTile = cap / 32; // cap >= 4096
	int begin = 0, batch = width;
	int printAt = 0;
	// Bit i means the CPU has already proved rank begin+i. Never tighten
	// its GPU mask before its predecessors commit: an earlier root must
	// still see later portals' original flood masks. At most 32 roots.
	U ready = 0;
	while (begin < n)
	{
		if (progress && begin >= printAt)
		{
			progress(begin, n);
			printAt = begin + std::max(1, n / 50);
		}
		batch = std::min(batch, n - begin);
		Queue q = {begin, cap, jobCap, linkCap, jobs.p, links.p, &cursor.p->counts, output.p, witness.p,
				   scout ? scouts.p : nullptr, examples.p, 0, int(slots), {}};
		const Wave base = {nodes.p, masks.p};
		GPU(cudaMemset(output.p, 0, batch * pitch * sizeof(U)));
		if (q.scouts)
			GPU(cudaMemset(q.scouts, 0, size_t(batch) * n * scoutSize * sizeof(U)));
		GPU(cudaMemset(witness.p, 0x7f, batch * n * sizeof(int)));
		++stats.batches;
		Cursor state = {};
		state.peak = batch;
		const Counts &c = state.counts;
		bool retry = false;
		for (;;)
		{
			// Scouts always consume a whole wave. A withheld child forces
			// a complete second pass, retaining proofs but no coverage hints.
			TileLimits limit = {2 * singleTile, 8 * singleTile};
			if (q.scouts)
				limit = {cap, cap};
			else if (batch == 1)
				limit = {singleTile, singleTile};
			state.top = state.waiting = state.pending = 0;
			state.dst = cap;
			state.prior = -1;
			state.take = batch;
			GPU(cudaMemcpy(cursor.p, &state, sizeof(state), cudaMemcpyHostToDevice));
			init<<<batch, BLOCK>>>(d, base, begin, ready);
			GPU(cudaGetLastError());
			do
			{
				// The next tile size is device-owned. Use grid strides with
				// the old advance limit, not a guess at the live job count.
				// Launch order is the barrier between phases. Completed or
				// rejected passes leave the rest of this group inert.
				constexpr int steps = 12;
				constexpr int blocks = 16384 / WARPS;
				if (epoch > ~U(0) - steps)
				{
					GPU(cudaMemset(examples.p, 0, exampleCount * sizeof(Stamp)));
					epoch = 0;
				}
				for (int j = 0; j < steps; ++j)
				{
					q.epoch = ++epoch;
					if (wide)
						expand<true><<<blocks, BLOCK>>>(d, q, base, cursor.p);
					else
						expand<false><<<blocks, BLOCK>>>(d, q, base, cursor.p);
					GPU(cudaGetLastError());
					if (wide)
						advance<true><<<blocks, BLOCK>>>(d, q, base, cursor.p);
					else
						advance<false><<<blocks, BLOCK>>>(d, q, base, cursor.p);
					GPU(cudaGetLastError());
					turn<<<1, 1>>>(cursor.p, cap, limit, jobCap, linkCap);
					GPU(cudaGetLastError());
				}
				DOWNLOAD(&state, cursor.p, sizeof(state));
			} while (state.take > 0);
			retry = state.take < 0;
			if (retry || !q.scouts || !c.truncated)
				break;
			q.scouts = nullptr;
		}
		stats.work += state.work;
		stats.jobs += state.jobs;
		const int peak = state.peak;
		stats.largest = std::max(stats.largest, peak);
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
						c.next, c.links, state.waiting + state.pending - state.take);
				return -3;
			}
			batch = (batch + 1) / 2;
			continue;
		}
		GPU(cudaMemcpy2D(results.data(), w * sizeof(U), output.p, pitch * sizeof(U),
						 w * sizeof(U), batch, cudaMemcpyDeviceToHost));
		DOWNLOAD(proofs.data(), witness.p, batch * n * sizeof(int));
		history.resize(c.links);
		if (c.links)
			DOWNLOAD(history.data(), links.p, c.links * sizeof(Link));
		int accepted = 0;
		const U saved = ready;
		for (int i = 0; i < batch; ++i)
		{
			const int root = m.sorted[begin + i];
			U *confirmed = vis + w * root;
			U *row = results.data() + w * i;
			const U bit = 1u << i;
			if (saved & bit)
				std::copy_n(confirmed, w, row);
			else if (prove(m, vis, begin, begin + i, row, proofs.data() + i * n, history))
			{
				std::copy_n(row, w, confirmed);
				ready |= bit;
			}
			else
			{
				// A missing predecessor must never certify another row.
				// prove() requires at least the target bit of every such
				// dependency, so an empty row fails closed, even on retries.
				std::fill_n(confirmed, w, 0u);
				continue;
			}
			if (accepted == i)
				++accepted;
		}
		// The first root of every batch has no speculative dependencies.
		if (!accepted)
			return -5;
		if (saved & (~0u >> (readyBits - accepted)))
		{
			// The GPU never computed held rows in this attempt. Restore
			// the merged prefix only, in rank order, before publication.
			GPU(cudaMemcpy2D(output.p, pitch * sizeof(U), results.data(), w * sizeof(U),
							 w * sizeof(U), accepted, cudaMemcpyHostToDevice));
		}
		ready = accepted == readyBits ? 0 : ready >> accepted;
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
		else if (batch < width && (batch != 1 || peak <= singleTile) && peak < cap / 8 && c.links < linkCap / 3)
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
