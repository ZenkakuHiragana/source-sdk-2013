// Build with the VRAD Win64 defines and the SDK's polylib.cpp.
// Substitute only the outer worker lock and thread count; no BSP required.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include "cmdlib.h"
#include "polylib.h"
#include "threads.h"

int numthreads = 8;
static std::mutex pool;
static std::atomic<int> locks;
void ThreadLock()
{
	pool.lock();
	++locks;
}
void ThreadUnlock()
{
	pool.unlock();
}

#define REQUIRE(condition) do { if (!(condition)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::abort(); } } while (0)

static void Exercise( int id )
{
	for ( int count = 3; count < WINDING_POOL_SIZE; ++count )
	{
		winding_t *live;
		{
			CFaceWindingScope face( true );
			live = AllocWinding( count );
			live->p[count - 1].x = float(id);
			winding_t *other = AllocWinding( count );
			REQUIRE( live != other );
			FreeWinding( other );
			winding_t *again = AllocWinding( count );
			REQUIRE( again == other && again->numpoints == 0 && again->next == NULL );
			REQUIRE( again->maxpoints == count );
			FreeWinding( again );
		}
		REQUIRE( live->p[count - 1].x == float(id) );
		FreeWinding( live );
	}
}

int main()
{
	{
		CFaceWindingScope disabled( false );
		FreeWinding( AllocWinding( 4 ) );
	}
	REQUIRE( locks == 2 );
	winding_t *cached;
	{
		CFaceWindingScope face( true );
		cached = AllocWinding( 4 );
		FreeWinding( cached );
		for ( int i = 1; i < 1000; ++i )
			FreeWinding( AllocWinding( 4 ) );
		REQUIRE( locks == 3 );
	}
	REQUIRE( locks == 4 );
	// No worker is running yet and this size's shared list was empty.
	winding_t *returned = AllocWinding( 4 );
	REQUIRE( returned == cached );
	FreeWinding( returned );
	std::thread workers[8];
	for ( int i = 0; i < 8; ++i )
		workers[i] = std::thread( Exercise, i );
	for ( auto &worker : workers )
		worker.join();
	std::puts( "Windings passed: local reuse, shared return, escaped samples, eight workers." );
}
