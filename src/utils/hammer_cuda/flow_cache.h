#pragma once

#include "flow.h"
#include <windows.h>
#include <wchar.h>
#include <bcrypt.h>
#include <wincrypt.h>
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "bcrypt.lib")

namespace portal_flow
{
static const char SidecarTag[] = "VBUILD-FLOW-1";
// Cache only completed full-visibility rows, never a BSP or a pointer.
// A private -viscache directory retains its original, checksum-only format.
// An automatically discovered sidecar may arrive with somebody else's map.
// Bind its header (input + digest of the rows) to the current Windows user.
// The rows themselves are not secret. Never take their size from the file.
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
	bool sidecar = false;
	Digest key;
	DWORD bytes = 0;

	bool Rows(const unsigned *vis, Digest &digest) const
	{
		Hash hash;
		return hash.Add(&key, sizeof(key)) && hash.Add(vis, bytes) && hash.Finish(digest);
	}

	static bool Transfer(HANDLE file, void *data, DWORD size, bool write)
	{
		DWORD done = 0;
		return (write ? WriteFile(file, data, size, &done, NULL)
					  : ReadFile(file, data, size, &done, NULL)) && done == size;
	}

	// The tag identifies files we may replace, not files we may trust.
	// Check the stored representation too, independently of whether
	// Windows can still decode a modified envelope.
	static bool Tag(HANDLE file, bool write)
	{
		char buf[sizeof(SidecarTag)];
		memcpy(buf, SidecarTag, sizeof(buf));
		return Transfer(file, buf, sizeof(buf), write) && !memcmp(buf, SidecarTag, sizeof(buf));
	}

	static bool Envelope(HANDLE file, DATA_BLOB &data, bool write)
	{
		Digest saved, actual;
		Hash hash;
		if (!write && (!Transfer(file, &saved, sizeof(saved), false) ||
					   !Transfer(file, data.pbData, data.cbData, false)))
			return false;
		if (!hash.Add(data.pbData, data.cbData) || !hash.Finish(actual))
			return false;
		if (!write)
			return !memcmp(&actual, &saved, sizeof(saved));
		return Transfer(file, &actual, sizeof(actual), true) && Transfer(file, data.pbData, data.cbData, true);
	}

	static const DWORD MaxEnvelope = 2048;
	bool ReadHeader(HANDLE file, Header &h) const
	{
		LARGE_INTEGER size;
		if (!GetFileSizeEx(file, &size))
			return false;
		if (!sidecar)
			return size.QuadPart == LONGLONG(bytes + sizeof(h)) && Transfer(file, &h, sizeof(h), false);

		BYTE sealed[MaxEnvelope];
		const LONGLONG fixed = bytes + sizeof(SidecarTag) + sizeof(Digest);
		if (size.QuadPart <= fixed || size.QuadPart > fixed + LONGLONG(sizeof(sealed)) || !Tag(file, false))
			return false;
		DATA_BLOB in = { DWORD(size.QuadPart - fixed), sealed }, out = {};
		if (!Envelope(file, in, false) ||
			!CryptUnprotectData(&in, NULL, NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &out))
			return false;
		const bool valid = out.cbData == sizeof(h);
		if (valid)
			memcpy(&h, out.pbData, sizeof(h));
		LocalFree(out.pbData);
		return valid;
	}

	bool WriteHeader(HANDLE file, Header &h) const
	{
		if (!sidecar)
			return Transfer(file, &h, sizeof(h), true);
		DATA_BLOB in = { sizeof(h), reinterpret_cast<BYTE *>(&h) }, out = {};
		if (!CryptProtectData(&in, L"vbuild visibility", NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &out))
			return false;
		const bool ok = out.cbData <= MaxEnvelope && Tag(file, true) && Envelope(file, out, true);
		LocalFree(out.pbData);
		return ok;
	}

	const char *failure = "check permissions and free space";

	bool Write(HANDLE file, Header &h, const unsigned *vis) const
	{
		DWORD n;
		return WriteHeader(file, h) &&
			WriteFile(file, vis, bytes, &n, NULL) && n == bytes && FlushFileBuffers(file);
	}

	// Use one exclusive handle for identification and writing. In particular,
	// never check one file and later replace a different one by name. This
	// slot is disposable: an interrupted write may lose the previous entry.
	bool SaveSidecar(Header &h, const unsigned *vis)
	{
		HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE | DELETE, 0, NULL,
								  OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
		if (file == INVALID_HANDLE_VALUE)
		{
			failure = "cannot open sidecar exclusively for writing";
			return false;
		}
		const bool existed = GetLastError() == ERROR_ALREADY_EXISTS;
		BY_HANDLE_FILE_INFORMATION info;
		if (!GetFileInformationByHandle(file, &info) || info.nNumberOfLinks != 1 ||
			(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) || (existed && !Tag(file, false)))
		{
			failure = "leaving unrecognized or linked sidecar untouched";
			CloseHandle(file);
			return false;
		}

		// From the first destructive change to the last flush, process exit
		// removes the partial file. No per-run temporary files beside the VMF.
		FILE_DISPOSITION_INFO disposition = { TRUE };
		LARGE_INTEGER start = {};
		bool ok = SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition)) &&
			SetFilePointerEx(file, start, NULL, FILE_BEGIN) && SetEndOfFile(file) && Write(file, h, vis);
		if (ok)
		{
			disposition.DeleteFile = FALSE;
			ok = SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition)) != 0;
		}
		if (!ok)
			failure = "sidecar write failed; check Windows profile, storage and file permissions";
		return CloseHandle(file) && ok;
	}

public:
	const char *Failure() const { return failure; }

	bool Prepare(const char *location, bool adjacent, HMODULE solver, const Map &m, int vertices)
	{
		// Size comes exclusively from the current map. Limit the on-disk
		// row array to 128 MiB and never allocate from a file header.
		const size_t size = size_t(m.n) * m.words * sizeof(unsigned);
		if (!size || size > (128u << 20))
			return false;
		if (!MultiByteToWideChar(CP_ACP, MB_ERR_INVALID_CHARS, location, -1, path, MAX_PATH))
			return false;
		if (path[1] != L':' || (path[2] != L'\\' && path[2] != L'/') ||
			(!adjacent && wcslen(path) > MAX_PATH - 48))
			return false;
		sidecar = adjacent;
		if (sidecar)
		{
			const wchar_t suffix[] = L".vviscache";
			const size_t len = wcslen(path);
			if (len <= _countof(suffix) || _wcsicmp(path + len + 1 - _countof(suffix), suffix) ||
				wcschr(path + 2, L':'))
				return false;
		}
		else
		{
			DWORD attr = GetFileAttributesW(path);
			if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY))
				return false;
			wcscat_s(path, L"\\vvis-flow-v1.bin");
		}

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
								  OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN |
								  (sidecar ? FILE_FLAG_OPEN_REPARSE_POINT : 0), NULL);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		Header h;
		Digest actual;
		bool hit = ReadHeader(file, h) && !memcmp(&key, &h.input, sizeof(key)) &&
			Transfer(file, vis, bytes, false) &&
			Rows(vis, actual) && !memcmp(&actual, &h.rows, sizeof(actual));
		CloseHandle(file);
		return hit;
	}

	bool Save(const unsigned *vis)
	{
		Header h;
		h.input = key;
		if (!Rows(vis, h.rows))
			return false;
		if (sidecar)
			return SaveSidecar(h, vis);

		// A simultaneous reader sees a complete old or new file. Concurrent
		// writers can evict one another, but never append to a shared file.
		wchar_t temp[MAX_PATH];
		if (_snwprintf_s(temp, _TRUNCATE, L"%ls.%lu.tmp", path, GetCurrentProcessId()) < 0)
			return false;
		HANDLE file = CreateFileW(temp, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		const bool ok = Write(file, h, vis);
		if (CloseHandle(file) && ok && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING))
			return true;
		DeleteFileW(temp);
		return false;
	}
};
} // namespace portal_flow
