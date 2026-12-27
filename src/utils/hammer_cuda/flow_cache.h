#pragma once

#include "flow.h"
#include <windows.h>
#include <wchar.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

namespace portal_flow
{
// Cache only completed full-visibility rows, never a BSP or a pointer.
// One slot per caller-selected private directory. A checksum detects
// accidental damage, not deliberate changes by someone who can write there.
class FlowCache
{
	struct Digest { unsigned char bytes[32]; };
	struct Header { Digest input, rows; };

	class Hash
	{
		BCRYPT_ALG_HANDLE provider = NULL;
		BCRYPT_HASH_HANDLE handle = NULL;
	public:
		Hash()
		{
			if (BCryptOpenAlgorithmProvider(&provider, BCRYPT_SHA256_ALGORITHM, NULL, 0) >= 0)
				BCryptCreateHash(provider, &handle, NULL, 0, NULL, 0, 0);
		}
		Hash(const Hash &) = delete;
		Hash &operator=(const Hash &) = delete;
		~Hash()
		{
			if (handle) BCryptDestroyHash(handle);
			if (provider) BCryptCloseAlgorithmProvider(provider, 0);
		}
		bool Add(const void *p, size_t bytes)
		{
			return handle && bytes <= MAXDWORD &&
				BCryptHashData(handle, (PUCHAR)p, ULONG(bytes), 0) >= 0;
		}
		bool Finish(Digest &d)
		{
			return handle && BCryptFinishHash(handle, d.bytes, sizeof(d.bytes), 0) >= 0;
		}
	};

	static bool Binary(HMODULE module, Digest &digest)
	{
		wchar_t path[MAX_PATH];
		DWORD len = GetModuleFileNameW(module, path, MAX_PATH);
		if (!len || len >= MAX_PATH)
			return false;
		HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL,
								  OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		Hash hash;
		unsigned char block[16384];
		DWORD n;
		bool ok = false;
		while (ReadFile(file, block, sizeof(block), &n, NULL))
		{
			if (!n)
			{
				ok = hash.Finish(digest);
				break;
			}
			if (!hash.Add(block, n))
				break;
		}
		CloseHandle(file);
		return ok;
	}

	wchar_t path[MAX_PATH] = {};
	Digest key;
	DWORD bytes = 0;

	bool Rows(const unsigned *vis, Digest &digest) const
	{
		Hash hash;
		return hash.Add(&key, sizeof(key)) && hash.Add(vis, bytes) && hash.Finish(digest);
	}

public:
	bool Prepare(const char *directory, HMODULE solver, const Map &m, int vertices)
	{
		// Size comes exclusively from the current map. Limit the on-disk
		// row array to 128 MiB and never allocate from a file header.
		const size_t size = size_t(m.n) * m.words * sizeof(unsigned);
		if (!size || size > (128u << 20))
			return false;
		if (!MultiByteToWideChar(CP_ACP, MB_ERR_INVALID_CHARS, directory, -1, path, MAX_PATH))
			return false;
		if (path[1] != L':' || (path[2] != L'\\' && path[2] != L'/') ||
			wcslen(path) > MAX_PATH - 48)
			return false;
		DWORD attr = GetFileAttributesW(path);
		if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY))
			return false;
		wcscat_s(path, L"\\vvis-flow-v1.bin");

		static const char format[] = "PortalFlow rows v1";
		HMODULE host;
		Digest tools[2];
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
				GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)format, &host) ||
			!Binary(host, tools[0]) || !Binary(solver, tools[1]))
			return false;

		// Hash the exact inputs *after* BasePortalVis and sorting. Include
		// the candidate masks, which reflect options such as the VIS radius.
		static_assert(sizeof(Portal) == 48 && sizeof(V) == 12, "PortalFlow cache layout");
		const int shape[] = {m.n, m.leaves, m.words, vertices};
		Hash hash;
		if (!hash.Add(format, sizeof(format)) || !hash.Add(tools, sizeof(tools)) ||
			!hash.Add(shape, sizeof(shape)) || !hash.Add(m.portals, m.n * sizeof(Portal)) ||
			!hash.Add(m.vertices, vertices * sizeof(V)) || !hash.Add(m.start, (m.leaves + 1) * sizeof(int)) ||
			!hash.Add(m.edges, m.n * sizeof(int)) || !hash.Add(m.sorted, m.n * sizeof(int)) ||
			!hash.Add(m.flood, size) || !hash.Finish(key))
			return false;
		bytes = DWORD(size);
		return true;
	}

	bool Load(unsigned *vis) const
	{
		HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL,
								  OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		LARGE_INTEGER size;
		Header h;
		DWORD n;
		Digest actual;
		bool hit = GetFileSizeEx(file, &size) && size.QuadPart == LONGLONG(sizeof(h) + bytes) &&
			ReadFile(file, &h, sizeof(h), &n, NULL) && n == sizeof(h) && !memcmp(&key, &h.input, sizeof(key)) &&
			ReadFile(file, vis, bytes, &n, NULL) && n == bytes &&
			Rows(vis, actual) && !memcmp(&actual, &h.rows, sizeof(actual));
		CloseHandle(file);
		return hit;
	}

	bool Save(const unsigned *vis) const
	{
		Header h;
		h.input = key;
		if (!Rows(vis, h.rows))
			return false;
		// A simultaneous reader sees a complete old or new file. Concurrent
		// writers can evict one another, but never append to a shared file.
		wchar_t temp[MAX_PATH];
		if (_snwprintf_s(temp, _TRUNCATE, L"%ls.%lu.tmp", path, GetCurrentProcessId()) < 0)
			return false;
		HANDLE file = CreateFileW(temp, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		DWORD n;
		bool ok = WriteFile(file, &h, sizeof(h), &n, NULL) && n == sizeof(h) &&
			WriteFile(file, vis, bytes, &n, NULL) && n == bytes && FlushFileBuffers(file);
		if (CloseHandle(file) && ok && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING))
			return true;
		DeleteFileW(temp);
		return false;
	}
};
} // namespace portal_flow
