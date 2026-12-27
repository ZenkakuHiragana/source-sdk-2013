#pragma once

// The CUDA runtime is optional. Only load the companion next to the tool,
// never a DLL from the current directory (usually the map source folder).
#ifdef _WIN64
#include <windows.h>
#include <wchar.h>
namespace hammer_cuda
{
inline HMODULE LoadCompanion()
{
	wchar_t path[MAX_PATH];
	DWORD len = GetModuleFileNameW(NULL, path, MAX_PATH);
	if (!len || len >= MAX_PATH)
		return NULL;
	wchar_t *slash = wcsrchr(path, L'\\');
	if (!slash || wcscpy_s(slash + 1, MAX_PATH - (slash + 1 - path), L"hammer_cuda.dll"))
		return NULL;
	return LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
}
} // namespace hammer_cuda
#endif
