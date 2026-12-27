// SPDX-License-Identifier: Apache-2.0
//
// The headers precompiled for bm's Objective-C files, in the order most of
// them import them. The macro comes first, as it does in those files, so the
// precompiled Accelerate declarations are the ones they would get alone.
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
