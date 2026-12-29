//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: 
//
//=============================================================================//

#ifndef LEAF_AMBIENT_LIGHTING_H
#define LEAF_AMBIENT_LIGHTING_H
#ifdef _WIN32
#pragma once
#endif


#ifdef _WIN64
// Local LDR only. ComputePerLeafAmbientLighting joins before consuming.
void StartLeafLead(size_t transferCommit);
#endif
void ComputePerLeafAmbientLighting();


#endif // LEAF_AMBIENT_LIGHTING_H
