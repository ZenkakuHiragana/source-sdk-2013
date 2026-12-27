#pragma once
namespace bounce
{
struct RGB
{
	float x, y, z;
};
struct Entry
{
	int src;
	float weight;
};
struct Dots
{
	float dot[4];
};
struct Patch
{
	int first, last, bump;
	RGB color;
};
struct Light
{
	RGB value[4];
};
typedef void *(*Create)(int, const Patch *, int, const Entry *, int, const Dots *);
typedef bool (*Gather)(void *, const RGB *, Light *);
typedef void (*Release)(void *);
} // namespace bounce
