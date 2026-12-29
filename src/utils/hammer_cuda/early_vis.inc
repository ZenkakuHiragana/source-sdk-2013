// Private early-VIS barrier (vrad.cpp, Win64). The driver owns both
// fresh BSPs. Only the LDR pass reads the pipe. HDR reopens LDR's BSP.
#include "tier1/checksum_crc.h"

namespace
{
const int EarlyTagBytes = 16;
char earlyTag[EarlyTagBytes + 1];

void SetEarlyTag(const char *tag)
{
	if (earlyTag[0] || !tag || strlen(tag) != EarlyTagBytes ||
	    strspn(tag, "0123456789abcdef") != EarlyTagBytes)
		Error("Early VIS: expected one fresh 16-digit hex job tag.");
	memcpy(earlyTag, tag, sizeof(earlyTag));
}

bool EarlyVisPending()
{
	return earlyTag[0] && !g_bHDR;
}

void PrepareEarlyVis()
{
	const bool pending = EarlyVisPending();
	if (numleafs <= 0 || numleafs > MAX_MAP_LEAFS || pending != (visdatasize == 0))
		Error("Early VIS: expected fresh geometry, then a lit BSP with VIS.");

	// bsplib::BuildClusterTable sizes g_ClusterLeaves from this field.
	// Keep normal bounce and ambient settings; check the received row
	// count against this geometry-derived count at the barrier.
	if (pending)
		dvis->numclusters = CountClusters();
}

// One bounded wait for the entire byte stream, including the final EOF.
class EarlyPipe
{
	HANDLE pipe;
	DWORD start;

	DWORD Pending()
	{
		for (;;)
		{
			DWORD avail = 0;
			if (GetTickCount() - start >= 300000)
				Error("Early VIS: driver timed out.");
			if (!PeekNamedPipe(pipe, NULL, 0, NULL, &avail, NULL))
			{
				if (GetLastError() == ERROR_BROKEN_PIPE)
					return 0;
				Error("Early VIS: driver pipe failed.");
			}
			if (avail)
				return avail;
			Sleep(2);
		}
	}
public:
	EarlyPipe() : pipe(GetStdHandle(STD_INPUT_HANDLE)), start(GetTickCount()) {}

	void Read(void *dest, DWORD count)
	{
		while (count)
		{
			DWORD avail = Pending(), done = 0;
			if (!avail || !ReadFile(pipe, dest, avail < count ? avail : count, &done, NULL) || !done)
				Error("Early VIS: incomplete data.");
			dest = static_cast<byte *>(dest) + done;
			count -= done;
		}
	}

	void End()
	{
		if (Pending())
			Error("Early VIS: trailing data.");
	}
};

// Our VVIS writes all PVS rows followed by all PAS rows, densely packed.
// Bound both input reads and decoded lengths before any DecompressVis.
static bool ValidEarlyRows(int clusters, int bytes)
{
	int pos = sizeof(int) * (1 + 2*clusters);
	if (bytes < pos || dvis->numclusters != clusters)
		return false;
	for (int kind = 0; kind != 2; ++kind)
	{
		for (int i = 0; i < clusters; ++i)
		{
			// dvis_t declares only eight placeholder entries. Read the
			// bounded variable-length directory from the backing bytes.
			int offset;
			memcpy(&offset, dvisdata + sizeof(int) * (1 + 2*i + kind), sizeof(offset));
			if (offset != pos)
				return false;
			int left = (clusters + 7) / 8;
			while (left)
			{
				if (pos >= bytes)
					return false;
				if (dvisdata[pos++])
					--left;
				else
				{
					if (pos >= bytes || !dvisdata[pos] || dvisdata[pos] > left)
						return false;
					left -= dvisdata[pos++];
				}
			}
		}
	}
	return pos == bytes;
}

static void FinishEarlyVis()
{
	const double ready = Plat_FloatTime();
	const int clusters = dvis->numclusters;
	if (clusters <= 0 || clusters > MAX_MAP_CLUSTERS)
		Error("Early VIS: invalid cluster count.");
	EarlyPipe pipe;
	char tag[EarlyTagBytes];
	pipe.Read(tag, sizeof(tag));
	if (memcmp(tag, earlyTag, sizeof(tag)))
		Error("Early VIS: wrong job.");
	// early_vis.py: 16 ASCII bytes followed by <4s5I, little endian.
	struct Header
	{
		char magic[4];
		unsigned leaves, clusters, bytes, leafCRC, payloadCRC;
	} header;
	static_assert(sizeof(Header) == 24, "early VIS header");
	pipe.Read(&header, sizeof(header));
	if (memcmp(header.magic, "VIS1", 4) || header.leaves != unsigned(numleafs) ||
	    header.clusters != unsigned(clusters) || header.bytes > sizeof(dvisdata) ||
	    header.leafCRC != CRC32_ProcessSingleBuffer(dleafs, numleafs*sizeof(*dleafs)))
		Error("Early VIS: wrong header or geometry.");

	// On any error the job exits before lighting or writing. visdatasize
	// stays zero until all data and both sets of rows have been checked.
	const int size = header.bytes;
	CUtlVector<byte> fog;
	fog.SetCount(numleafs);
	const int waterBytes = numleafs * sizeof(*g_LeafMinDistToWater);
	pipe.Read(dvisdata, size);
	pipe.Read(fog.Base(), numleafs);
	pipe.Read(g_LeafMinDistToWater, waterBytes);
	pipe.End();

	CRC32_t crc;
	CRC32_Init(&crc);
	CRC32_ProcessBuffer(&crc, dvisdata, size);
	CRC32_ProcessBuffer(&crc, fog.Base(), numleafs);
	CRC32_ProcessBuffer(&crc, g_LeafMinDistToWater, waterBytes);
	CRC32_Final(&crc);
	if (crc != header.payloadCRC)
		Error("Early VIS: damaged data.");
	if (!ValidEarlyRows(clusters, size))
		Error("Early VIS: invalid PVS/PAS rows.");
	for (int i = 0; i < numleafs; ++i)
	{
		if (fog[i] > 1 || (fog[i] && (dleafs[i].contents & CONTENTS_SOLID)))
			Error("Early VIS: bad fog flag.");
		dleafs[i].contents &= ~CONTENTS_TESTFOGVOLUME;
		if (fog[i])
			dleafs[i].contents |= CONTENTS_TESTFOGVOLUME;
	}
	visdatasize = size;
	Msg("Early VIS: joined %d clusters, %d leaves, %d bytes; prep %.6f wait %.6f.\n",
	    clusters, numleafs, size, ready - g_flStartTime, Plat_FloatTime() - ready);
}
} // namespace
