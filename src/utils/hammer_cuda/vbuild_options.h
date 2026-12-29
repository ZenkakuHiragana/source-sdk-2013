#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <cwchar>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

struct Options
{
	bool json = false, verbose = false, serial = false, probePrt = false, dryrun = false, help = false;
	bool noCache = false, fixedEnv = false;
	std::filesystem::path map, game, radGame, vbsp, bin, visCache;
};

inline std::string Utf8( const std::wstring &text )
{
	if ( text.empty() )
		return std::string();
	if ( text.size() > 0x7fffffff )
		throw std::runtime_error( "string is too long for UTF-8 conversion" );
	const int wideLength = static_cast<int>( text.size() );
	const int length = WideCharToMultiByte( CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), wideLength, nullptr, 0, nullptr, nullptr );
	if ( length <= 0 )
		throw std::runtime_error( "string contains invalid UTF-16" );
	std::string result( static_cast<size_t>( length ), '\0' );
	if ( WideCharToMultiByte( CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), wideLength, result.data(), length, nullptr, nullptr ) != length )
		throw std::runtime_error( "UTF-8 conversion failed" );
	return result;
}

inline std::string Json( const std::string &utf8 )
{
	static const char hex[] = "0123456789abcdef";
	std::string result;
	result.reserve( utf8.size() + 2 );
	result += '"';
	for ( const char ch : utf8 )
	{
		const unsigned char c = static_cast<unsigned char>( ch );
		switch ( c )
		{
		case '"': result += "\\\""; break;
		case '\\': result += "\\\\"; break;
		case '\b': result += "\\b"; break;
		case '\f': result += "\\f"; break;
		case '\n': result += "\\n"; break;
		case '\r': result += "\\r"; break;
		case '\t': result += "\\t"; break;
		default:
			if ( c < 0x20 || c == 0x7f )
			{
				result += "\\u00";
				result += hex[c >> 4];
				result += hex[c & 15];
			}
			else
			{
				result += ch;
			}
			break;
		}
	}
	result += '"';
	return result;
}

inline std::string Usage()
{
	return
		"Usage: vbuild.exe [options] -game <dir> <map.vmf>\n"
		"\n"
		"Compiles a VMF with vbsp, then runs the CUDA vvis and vrad.\n"
		"\n"
		"Required:\n"
		"  <map>             VMF file. \".vmf\" is appended when no extension is given.\n"
		"  -game <dir>       Game directory (the one containing gameinfo.txt).\n"
		"\n"
		"Optional:\n"
		"  -radgame <dir>    Game directory passed to vrad. Default: -game.\n"
		"  -vbsp <exe>       vbsp executable. Default: <game>\\..\\bin\\win64\\vbsp.exe.\n"
		"  -bin <dir>        Directory containing the CUDA tools. Default: vbuild.exe's directory.\n"
		"  -json             Print machine-readable JSON output.\n"
		"  -verbose          Print detailed progress.\n"
		"  -nocache          Skip automatic <map>.vviscache beside the VMF.\n"
		"  -fixedenv         Use a trusted vbuild-env.txt profile for VBSP only.\n"
		"  -viscache <dir>   Reuse Full VIS rows in a trusted private directory.\n"
		"                   Waits for geometry; incompatible with -probeprt.\n"
		"  -probeprt         Race a disposable PRT (extra CPU; no cache).\n"
		"  -serial           Do not overlap build stages.\n"
		"  -dryrun           Validate and print the plan without running anything.\n"
		"  -help             Show this help.\n"
		"\n"
		"Accepted for compatibility (always enabled): -both -final -cuda_auto\n"
		"\n"
		"Paths must be shorter than MAX_PATH and representable in the system ANSI code page.\n";
}

namespace vbuild_options_detail
{
	inline bool Is( const wchar_t *arg, const wchar_t *name )
	{
		return _wcsicmp( arg, name ) == 0;
	}

	// lexically_normal keeps a trailing separator for "dir\"; drop it so parent_path() works.
	inline std::filesystem::path Tidy( const std::filesystem::path &path )
	{
		std::filesystem::path result = path.lexically_normal();
		if ( !result.has_filename() && result.has_relative_path() )
			result = result.parent_path();
		return result;
	}

	inline std::filesystem::path Absolute( const std::filesystem::path &path, const char *what )
	{
		std::error_code error;
		std::filesystem::path result = std::filesystem::absolute( path, error );
		if ( error )
			throw std::runtime_error( std::string( what ) + ": cannot make path absolute: " + Utf8( path.wstring() ) );
		return Tidy( result );
	}

	// Source SDK tools take narrow (ANSI) paths with MAX_PATH buffers.
	inline void CheckAnsi( const std::filesystem::path &path, const char *what )
	{
		const std::wstring &wide = path.native();
		if ( wide.empty() )
			throw std::runtime_error( std::string( what ) + ": empty path" );
		if ( wide.size() >= MAX_PATH )
			throw std::runtime_error( std::string( what ) + ": path is too long (MAX_PATH): " + Utf8( wide ) );
		const int wideLength = static_cast<int>( wide.size() );
		BOOL usedDefault = FALSE;
		const int length = WideCharToMultiByte( CP_ACP, WC_NO_BEST_FIT_CHARS, wide.data(), wideLength, nullptr, 0, nullptr, &usedDefault );
		if ( length <= 0 || usedDefault )
			throw std::runtime_error( std::string( what ) + ": path is not representable in the ANSI code page: " + Utf8( wide ) );
		std::string ansi( static_cast<size_t>( length ), '\0' );
		usedDefault = FALSE;
		if ( WideCharToMultiByte( CP_ACP, WC_NO_BEST_FIT_CHARS, wide.data(), wideLength, ansi.data(), length, nullptr, &usedDefault ) != length || usedDefault )
			throw std::runtime_error( std::string( what ) + ": path is not representable in the ANSI code page: " + Utf8( wide ) );
		if ( ansi.size() >= MAX_PATH )
			throw std::runtime_error( std::string( what ) + ": path is too long in ANSI (MAX_PATH): " + Utf8( wide ) );
		const int backLength = MultiByteToWideChar( CP_ACP, MB_ERR_INVALID_CHARS, ansi.data(), length, nullptr, 0 );
		if ( backLength <= 0 )
			throw std::runtime_error( std::string( what ) + ": path does not round-trip through the ANSI code page: " + Utf8( wide ) );
		std::wstring back( static_cast<size_t>( backLength ), L'\0' );
		if ( MultiByteToWideChar( CP_ACP, MB_ERR_INVALID_CHARS, ansi.data(), length, back.data(), backLength ) != backLength || back != wide )
			throw std::runtime_error( std::string( what ) + ": path does not round-trip through the ANSI code page: " + Utf8( wide ) );
	}

	inline std::filesystem::path ModuleDirectory()
	{
		std::vector<wchar_t> buffer( MAX_PATH );
		for ( ;; )
		{
			const DWORD size = static_cast<DWORD>( buffer.size() );
			const DWORD length = GetModuleFileNameW( nullptr, buffer.data(), size );
			if ( length == 0 )
				throw std::runtime_error( "GetModuleFileNameW failed" );
			if ( length < size )
				return std::filesystem::path( std::wstring( buffer.data(), length ) ).parent_path();
			if ( buffer.size() >= 32768 )
				throw std::runtime_error( "executable path is too long" );
			buffer.resize( buffer.size() * 2 );
		}
	}
}

inline Options Parse( int argc, wchar_t **argv )
{
	using namespace vbuild_options_detail;
	Options options;
	bool haveMap = false;
	auto value = [&]( int &i, const char *name ) -> std::filesystem::path {
		if ( i + 1 >= argc || argv[i + 1][0] == L'\0' )
			throw std::runtime_error( std::string( name ) + " requires a value" );
		return std::filesystem::path( argv[++i] );
	};

	for ( int i = 1; i < argc; ++i )
	{
		const wchar_t *arg = argv[i];
		if ( Is( arg, L"-help" ) || Is( arg, L"--help" ) || Is( arg, L"-h" ) || Is( arg, L"-?" ) || Is( arg, L"/?" ) )
			options.help = true;
		else if ( Is( arg, L"-json" ) )
			options.json = true;
		else if ( Is( arg, L"-verbose" ) )
			options.verbose = true;
		else if ( Is( arg, L"-nocache" ) )
			options.noCache = true;
		else if ( Is( arg, L"-fixedenv" ) )
			options.fixedEnv = true;
		else if ( Is( arg, L"-viscache" ) )
		{
			options.visCache = value( i, "-viscache" );
			if ( options.visCache.empty() )
				throw std::runtime_error( "missing -viscache directory" );
		}
		else if ( Is( arg, L"-probeprt" ) )
			options.probePrt = true;
		else if ( Is( arg, L"-serial" ) )
			options.serial = true;
		else if ( Is( arg, L"-dryrun" ) )
			options.dryrun = true;
		else if ( Is( arg, L"-both" ) || Is( arg, L"-final" ) || Is( arg, L"-cuda_auto" ) )
			continue;
		else if ( Is( arg, L"-game" ) )
			options.game = value( i, "-game" );
		else if ( Is( arg, L"-radgame" ) )
			options.radGame = value( i, "-radgame" );
		else if ( Is( arg, L"-vbsp" ) )
			options.vbsp = value( i, "-vbsp" );
		else if ( Is( arg, L"-bin" ) )
			options.bin = value( i, "-bin" );
		else if ( arg[0] == L'-' )
			throw std::runtime_error( "unknown option: " + Utf8( arg ) );
		else
		{
			if ( haveMap )
				throw std::runtime_error( "more than one map given: " + Utf8( arg ) );
			if ( arg[0] == L'\0' )
				throw std::runtime_error( "empty map path" );
			options.map = std::filesystem::path( arg );
			haveMap = true;
		}
	}

	if ( options.help )
		return options;

	if ( options.noCache && !options.visCache.empty() )
		throw std::runtime_error( "-nocache and -viscache are mutually exclusive" );
	if ( options.probePrt && !options.visCache.empty() )
		throw std::runtime_error( "-probeprt and -viscache are mutually exclusive" );
	if ( options.probePrt && options.serial )
		throw std::runtime_error( "-probeprt and -serial are mutually exclusive" );
	if ( !haveMap )
		throw std::runtime_error( "missing map (.vmf)" );
	if ( options.game.empty() )
		throw std::runtime_error( "missing -game <dir>" );

	if ( !options.map.has_extension() )
		options.map += L".vmf";
	else if ( _wcsicmp( options.map.extension().c_str(), L".vmf" ) != 0 )
		throw std::runtime_error( "map must be a .vmf file: " + Utf8( options.map.wstring() ) );

	options.map = Absolute( options.map, "map" );
	options.game = Absolute( options.game, "-game" );
	options.radGame = options.radGame.empty() ? options.game : Absolute( options.radGame, "-radgame" );
	options.vbsp = options.vbsp.empty()
		? Tidy( options.game.parent_path() / L"bin" / L"win64" / L"vbsp.exe" )
		: Absolute( options.vbsp, "-vbsp" );
	options.bin = options.bin.empty() ? Tidy( ModuleDirectory() ) : Absolute( options.bin, "-bin" );

	if ( !options.visCache.empty() )
	{
		options.visCache = Absolute( options.visCache, "-viscache" );
		CheckAnsi( options.visCache, "-viscache" );
		const auto &path = options.visCache.native();
		if ( path.size() > MAX_PATH - 48 || path.size() < 3 || path[1] != L':' )
			throw std::runtime_error( "Use a short local drive path for -viscache" );
	}
	CheckAnsi( options.map, "map" );
	CheckAnsi( options.game, "-game" );
	CheckAnsi( options.radGame, "-radgame" );
	CheckAnsi( options.vbsp, "-vbsp" );
	CheckAnsi( options.bin, "-bin" );
	return options;
}
