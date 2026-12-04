// The water sheets' material: isle23's water (ocean/WaterMaterial.js), shaded the same way, fed cheaply.
//
// isle23 drew its sea from a live FFT (4 cascades of displacement, derivatives and foam, every frame), a second
// render of the scene for refraction, a screen-space reflection march, a shore-wave model with its own
// simulation and foam, and eleven octaves of noise for the swamp algae. None of that runs here. What is kept is
// the look — the optics are the same equations, term for term — and every input they need comes from something
// that already exists or was baked once at load (WaterBake.js):
//
//   waves      vertex: three sine trains (the swell), shoaling toward the beach, stilled inland.
//              fragment: the baked wind-sea normal texture, read 3 times (2 on Light; 2 on fresh water) at
//              three sizes, each sliding downwind at its own speed, plus the swell's own analytic slope.
//              Mipmaps filter it with distance; what they filter away comes back as roughness (Cox-Munk slope
//              variance by wind speed), so a far sea glitters wide instead of turning to a mirror.
//   reflection the sky from the scene's own environment probe (1 cube lookup, blurred by that roughness), the
//              sun's glint (GGX), and the land: the reflected ray is walked over the terrain's height texture
//              in 5 widening steps and, where it lands, shows that hill's own image from the frame.
//   the body   SceneRenderer already copies the opaque colour and depth before the water pass. The bed, the
//              kelp and the hull are read from that copy at the refracted ray's end point (1 colour sample,
//              1-2 depth loads), dimmed per colour channel along the path through the water (Beer-Lambert,
//              each water's own absorption and scattering: islands/InlandWater.js), and the light the water
//              scatters back toward the eye is added in closed form — isle23's single-scattering integral.
//              That is what turns sand turquoise in the shallows and the deep sea ink blue, a lake teal,
//              a river olive and a marsh tea-black: no colour is painted on.
//   foam       whitecaps where two layers' baked crest maps coincide (threshold by the Whitecaps control);
//              surf as fronts that travel up the depth contours toward the beach and dissolve into the baked
//              foam lace, and a lace line where the water meets the sand.
//   swamps     blackwater mirror and floating algae mats, from two lookups of the baked fx texture.
//   below      seen from under water: Snell's window onto the sky with the sun in it, what stands above the
//              water inside the window, and total internal reflection of the water's own colour round it.
//
// Cost of a water pixel: 3 + 1 texture samples of the baked maps, 4 texel loads of the terrain's height texture
// (ground height and whose water it is, in one lookup), 1 cube sample, 1 colour sample + 1-2 depth loads of the
// frame's existing copy, 4 loads for the island's own shadow, and arithmetic. No pass, no target, no compute.
import { Material } from '../engine/render/Material.js';
import { ShaderModule, UniformBlock } from '../engine/gpu/Shader.js';
import { commonModule } from '../engine/render/wgsl/common.js';
import { shadowModule } from '../engine/render/wgsl/lighting.js';
import { Vector2, Vector4 } from '../engine/math/index.js';
import { getWaterTextures, waterFxModule, SLOPE_MAX } from './WaterBake.js';
// ---- the swell: three sine trains. angle: off the wind (rad); length: m; share: of the swell's amplitude
export const SWELL_TRAINS = [
	{ angle: 0.12, length: 37, share: 0.46 },
	{ angle: - 0.58, length: 21, share: 0.32 },
	{ angle: 0.86, length: 12.5, share: 0.22 },
];
export const SWELL_SPEED = 0.85; // of a deep-water wave's own phase speed
// ---- the baked wind sea, laid on the water at these sizes. tile: m to one repeat; angle: off the wind (rad);
// speed: how fast it slides downwind (m/s in a fresh breeze); gain: how much of its slope it lends
export const SEA_LAYERS = [
	{ tile: 7, angle: 0.31, speed: 1.1, gain: 0.5 },
	{ tile: 29, angle: - 0.42, speed: 2.3, gain: 0.8 },
	{ tile: 113, angle: 0.09, speed: 4.6, gain: 0.95 },
];
export const FRESH_LAYERS = [
	{ tile: 3.7, angle: 0.5, speed: 0.22, gain: 0.55 },
	{ tile: 13, angle: - 0.35, speed: 0.5, gain: 0.7 },
];
// ---- how much of the swell (disp) and of the ripples (slope) each fresh water keeps
export const STILL = {
	disp: { lake: 0.05, river: 0.09, swamp: 0.01 },
	slope: { lake: 0.34, river: 0.6, swamp: 0.1 },
};
// the swell shoals: this share of it is left where the water meets the sand, all of it from SHOAL_DEEP m down
export const SHOAL_MIN = 0.25, SHOAL_FROM = 0.3, SHOAL_DEEP = 3.0;
// beyond these distances from the eye the sea sheet's mesh is too coarse to carry the swell: it flattens out
const SEA_WAVE_NEAR = 60, SEA_WAVE_FAR = 200;
// what each Quality tier spends on the water
export const WATER_TIERS = {
	light: { layers: 2, sampler: 'smpLinearRepeat', landReflect: 0, cloudShadow: 0, sunShadow: 0 },
	balanced: { layers: 3, sampler: 'smpAniso4Repeat', landReflect: 1, cloudShadow: 1, sunShadow: 1 },
	high: { layers: 3, sampler: 'smpAnisoRepeat', landReflect: 1, cloudShadow: 1, sunShadow: 1 },
};
const f = ( x ) => Number( x ).toFixed( 6 );
const WATER_WGSL = /* wgsl */`
const WATER_IOR: f32 = 1.333;
// a refracted sample is usable when it lies this far behind the water surface (view depth, m)
const WATER_BEHIND: f32 = 0.05;
const WATER_SLOPE_MAX: f32 = ${ f( SLOPE_MAX ) };

// The ground under the water and whose water it is, in ONE bilinear lookup of the terrain's height texture
// (rgba: height, lake, river, swamp — islands/InlandWater.js): terrainHeightAt() and terrainInland() together.
struct WaterGround { h: f32, inl: vec4f };
fn waterGround( xz: vec2f ) -> WaterGround {
	let res = terrainParams.res;
	let fc = clamp( ( xz - terrainParams.origin ) / terrainParams.size * res - 0.5, vec2f( 0.0 ), vec2f( res - 1.001 ) );
	let t = fract( fc );
	let ii = vec2i( floor( fc ) );
	let a = textureLoad( terrainHeightTex, ii, 0 );
	let b = textureLoad( terrainHeightTex, ii + vec2i( 1, 0 ), 0 );
	let c = textureLoad( terrainHeightTex, ii + vec2i( 0, 1 ), 0 );
	let d = textureLoad( terrainHeightTex, ii + vec2i( 1, 1 ), 0 );
	let m = mix( mix( a, b, t.x ), mix( c, d, t.x ), t.y );
	let inside = all( xz >= vec2f( terrainParams.origin ) ) && all( xz <= vec2f( terrainParams.origin + terrainParams.size ) );
	var o: WaterGround;
	// (beyond the terrain window: the open ocean, deep)
	o.h = select( -120.0, m.x, inside );
	let fresh = select( vec3f( 0.0 ), m.yzw, inside );
	o.inl = vec4f( fresh, clamp( fresh.x + fresh.y + fresh.z, 0.0, 1.0 ) );
	return o;
}
// a per-kind value, by the weights of the fresh water here
fn waterKind( inl: vec4f, lake: f32, river: f32, swamp: f32 ) -> f32 {
	return ( inl.x * lake + inl.y * river + inl.z * swamp ) / max( inl.x + inl.y + inl.z, 1e-3 );
}
// the same, running from 1 on the open sea to the kind's value on fresh water
fn waterStill( inl: vec4f, lake: f32, river: f32, swamp: f32 ) -> f32 {
	return mix( 1.0, waterKind( inl, lake, river, swamp ), inl.w );
}
// how much of the swell stands over water this deep, of this kind
fn waterSwellAmp( depth: f32, inl: vec4f ) -> f32 {
	return ( ${ f( SHOAL_MIN ) } + ${ f( 1 - SHOAL_MIN ) } * smoothstep( ${ f( SHOAL_FROM ) }, ${ f( SHOAL_DEEP ) }, depth ) ) * waterStill( inl, ${ f( STILL.disp.lake ) }, ${ f( STILL.disp.river ) }, ${ f( STILL.disp.swamp ) } );
}
// The swell: three sine trains ( kx, kz, phase, amplitude m ), written each frame by WaterSheets.update() —
// whose surfaceAt() is the processor's copy of these two, so what floats rides the surface that is drawn.
fn waterSwell( p: vec2f ) -> f32 {
	return water.swell0.w * sin( dot( p, water.swell0.xy ) + water.swell0.z )
		+ water.swell1.w * sin( dot( p, water.swell1.xy ) + water.swell1.z )
		+ water.swell2.w * sin( dot( p, water.swell2.xy ) + water.swell2.z );
}
fn waterSwellSlope( p: vec2f ) -> vec2f {
	return water.swell0.xy * ( water.swell0.w * cos( dot( p, water.swell0.xy ) + water.swell0.z ) )
		+ water.swell1.xy * ( water.swell1.w * cos( dot( p, water.swell1.xy ) + water.swell1.z ) )
		+ water.swell2.xy * ( water.swell2.w * cos( dot( p, water.swell2.xy ) + water.swell2.z ) );
}
// A layer of the baked wind sea: l = ( cos, sin of its heading, 1 / tile, gain ), off = where it has slid to.
fn waterLayerUV( p: vec2f, l: vec4f, off: vec2f ) -> vec2f {
	return vec2f( l.x * p.x + l.y * p.y, l.x * p.y - l.y * p.x ) * l.z + off;
}
// its slope, turned back from the layer's heading into the world's
fn waterLayerSlope( t: vec4f, l: vec4f ) -> vec2f {
	let s = ( t.xy * 2.0 - 1.0 ) * WATER_SLOPE_MAX;
	return vec2f( l.x * s.x - l.y * s.y, l.y * s.x + l.x * s.y ) * l.w;
}
// exact unpolarized dielectric Fresnel, cosI > 0, eta = n2 / n1
fn waterFresnel( cosI: f32, eta: f32 ) -> f32 {
	let c = clamp( cosI, 0.0, 1.0 );
	let g2 = eta * eta - 1.0 + c * c;
	let g = sqrt( max( g2, 0.0 ) );
	let a = ( g - c ) / ( g + c );
	let b = ( c * ( g + c ) - 1.0 ) / ( c * ( g - c ) + 1.0 );
	return select( 0.5 * ( a * a ) * ( b * b + 1.0 ), 1.0, g2 < 0.0 );
}
fn waterPhaseHG( cosT: f32, g: f32 ) -> f32 {
	let g2 = g * g;
	return ( ( 1.0 - g2 ) / ( 4.0 * PI ) ) / pow( max( 1.0 + g2 - cosT * 2.0 * g, 1e-4 ), 1.5 );
}
fn waterDGGX( NdH: f32, a2: f32 ) -> f32 {
	let d = NdH * NdH * ( a2 - 1.0 ) + 1.0;
	return a2 / ( d * d * PI );
}
fn waterVSmith( NdL: f32, NdV: f32, a2: f32 ) -> f32 {
	let gv = NdL * sqrt( NdV * NdV * ( 1.0 - a2 ) + a2 );
	let gl = NdV * sqrt( NdL * NdL * ( 1.0 - a2 ) + a2 );
	return 0.5 / max( gv + gl, 1e-5 );
}
// the opaque scene's depth (the frame's own copy), by exact texel load
fn waterSceneDepthAt( uv: vec2f ) -> f32 {
	let size = vec2f( textureDimensions( waterSceneDepth ) );
	return textureLoad( waterSceneDepth, vec2i( clamp( uv, vec2f( 0.0 ), vec2f( 0.9999 ) ) * size ), 0 ).x;
}
// view-space position of the scene point at uv, vz metres along the view axis
fn waterViewPos( uv: vec2f, vz: f32 ) -> vec3f {
	return vec3f( ( uv.x * 2.0 - 1.0 ) / frame.proj[ 0 ][ 0 ], ( 1.0 - uv.y * 2.0 ) / frame.proj[ 1 ][ 1 ], -1.0 ) * vz;
}
// how much of the foam lace n shows for an amount of foam fo: its cell walls first, then all of it
fn waterFoamCover( fo: f32, n: f32 ) -> f32 {
	return sat( ( n + fo * 1.35 - 1.0 ) * 3.2 );
}
#if WATER_LAND_REFLECT
// The land in the water. The reflected ray is walked over the terrain's height texture in five widening steps
// (9 m .. 480 m); where it first runs under the land's skyline — the ground, and what stands on it above the
// beach — the hill there is what the water mirrors: its own image from the frame where it is on screen, a
// forest-dark stand-in where it is not. Returns ( colour, how much of the reflection it takes ).
fn waterLandReflection( P: vec3f, R: vec3f, light: vec3f ) -> vec4f {
	let hl = max( length( R.xz ), 1e-3 );
	let dir = R.xz / hl;
	let rise = max( R.y, 0.0 ) / hl;
	var t = 9.0;
	var tPrev = 0.0;
	var gapPrev = -1.0;
	var hitT = -1.0;
	var pen = 0.0;
	for ( var i = 0; i < 5; i++ ) {
		let ground = terrainHeightAt( P.xz + dir * t );
		let top = ground + smoothstep( 1.5, 6.0, ground ) * 7.0;
		let gap = top - ( P.y + rise * t );
		if ( gap > 0.0 ) {
			hitT = mix( tPrev, t, sat( -gapPrev / max( gap - gapPrev, 1e-3 ) ) );
			pen = gap / t;
			break;
		}
		tPrev = t;
		gapPrev = gap;
		t *= 2.7;
	}
	if ( hitT < 0.0 ) { return vec4f( 0.0 ); }
	let hp = vec3f( P.x + dir.x * hitT, P.y + rise * hitT, P.z + dir.y * hitT );
	var col = vec3f( 0.05, 0.085, 0.036 ) * ( light * ( max( frame.sunDir.y, 0.0 ) * 0.7 * INV_PI ) + frame.skyIrradiance );
	let c = frame.viewProj * vec4f( hp, 1.0 );
	if ( c.w > 0.0 ) {
		let uv = c.xy / c.w * vec2f( 0.5, -0.5 ) + 0.5;
		let edge = smoothstep( 0.0, 0.08, uv.x ) * smoothstep( 1.0, 0.92, uv.x ) * smoothstep( 0.0, 0.08, uv.y ) * smoothstep( 1.0, 0.92, uv.y );
		if ( edge > 0.0 ) { col = mix( col, min( textureSampleLevel( waterSceneColor, smpLinearClamp, uv, 0.0 ).rgb, vec3f( 40.0 ) ), edge ); }
	}
	// far hills stand in haze
	col = mix( col, frame.horizonColor, ( 1.0 - exp( -hitT * 0.0012 ) ) * 0.6 );
	return vec4f( col, smoothstep( 0.0, 0.035, pen ) );
}
#endif
`;
// Vertex: the swell, and nothing else.
const VERTEX = /* wgsl */`
	let wpos = ( v.model * vec4f( v.position, 1.0 ) ).xyz;
	let gnd = waterGround( wpos.xz );
#if SHEET_FRESH
	let reach = 1.0;
#else
	let reach = 1.0 - smoothstep( water.waveNear, water.waveFar, length( wpos.xz - frame.cameraPos.xz ) );
#endif
	let hgt = waterSwell( wpos.xz ) * waterSwellAmp( wpos.y - gnd.h, gnd.inl ) * reach;
	v.worldOffset = vec3f( 0.0, hgt, 0.0 );
	o.vWave = hgt;
`;
const OUTPUT = /* wgsl */`
	// ---- 1. everything that needs screen derivatives comes first, in uniform control flow: the baked maps
	let pxz = in.P.xz;
	let foot = max( length( fwidth( pxz ) ), 1e-4 );
#if SHEET_FRESH
	let ta = textureSample( waterWaveTex, WATER_SMP, waterLayerUV( pxz, water.fresh0, water.freshOff.xy ) );
	let tb = textureSample( waterWaveTex, WATER_SMP, waterLayerUV( pxz, water.fresh1, water.freshOff.zw ) );
	var slope = waterLayerSlope( ta, water.fresh0 ) + waterLayerSlope( tb, water.fresh1 );
	let crestSum = 0.0;
	let waveTex = ta.z + tb.z - 1.0;
	// the algae of still water: where the mats lie (64 m to a tile), and their clumps and fronds (8 m)
	let fxMat = textureSample( waterFxTex, smpLinearRepeat, pxz * ( 1.0 / 64.0 ) ).g;
	let fxFine = textureSample( waterFxTex, smpLinearRepeat, pxz * ( 1.0 / 8.0 ) );
	let lace = fxFine.a;
#else
	let ta = textureSample( waterWaveTex, WATER_SMP, waterLayerUV( pxz, water.layer0, water.layerOff01.xy ) );
	let tb = textureSample( waterWaveTex, WATER_SMP, waterLayerUV( pxz, water.layer1, water.layerOff01.zw ) );
	var slope = waterLayerSlope( ta, water.layer0 ) + waterLayerSlope( tb, water.layer1 );
#if WATER_LAYERS == 3
	let tc = textureSample( waterWaveTex, WATER_SMP, waterLayerUV( pxz, water.layer2, water.layerOff2.xy ) );
	slope += waterLayerSlope( tc, water.layer2 );
	let crestSum = tb.w * 0.55 + tc.w * 0.75;
	let waveTex = tb.z + tc.z - 1.0;
#else
	let crestSum = ta.w * 0.45 + tb.w * 0.85;
	let waveTex = ta.z + tb.z - 1.0;
#endif
	// foam lace (12.8 m to a tile), adrift downwind
	let lace = textureSample( waterFxTex, smpLinearRepeat, pxz * ( 1.0 / 12.8 ) + water.foamDrift ).a;
#endif
	// ---- 2. the ground under this water and whose water it is: one bilinear lookup
	let gnd = waterGround( pxz );
	let inl = gnd.inl;
	let colDepth = in.P.y - gnd.h;
	let depthFw = fwidth( colDepth );
#if SHEET_FRESH
	if ( inl.w <= 0.5 ) { discard; } // no lake, river or marsh here: this water is the sea sheet's
#else
	if ( inl.w > 0.5 ) { discard; } // a lake, river or marsh: its own sheet draws this water
#endif
	let toCam = frame.cameraPos - in.P;
	let dist = length( toCam );
	let V = toCam / max( dist, 1e-4 );
	let screenUV = in.pixel * frame.invResolution;
	let below = frame.cameraUnderwater > 0.5;
	// no sea inside a hull: the water behind the nearest face of the boat's hull volume is water the hull keeps out
	if ( water.hullActive > 0.5 && ! below ) {
		let hullDist = textureLoad( waterHullMask, vec2i( in.pixel ), 0 ).x;
		if ( hullDist > 0.01 && dist > hullDist - 0.02 ) { discard; }
	}
	// ---- 3. the surface: the baked ripples, stilled inland, over the swell's own slope
#if SHEET_FRESH
	let still = waterKind( inl, ${ f( STILL.slope.lake ) }, ${ f( STILL.slope.river ) }, ${ f( STILL.slope.swamp ) } );
	let reach = 1.0;
#else
	let still = waterStill( inl, ${ f( STILL.slope.lake ) }, ${ f( STILL.slope.river ) }, ${ f( STILL.slope.swamp ) } );
	let reach = 1.0 - smoothstep( water.waveNear, water.waveFar, dist );
#endif
	slope = slope * still + waterSwellSlope( pxz ) * ( waterSwellAmp( colDepth, inl ) * reach );
	let Nup = normalize( vec3f( -slope.x, 1.0, -slope.y ) );
	let L = frame.sunDir;
	let inlandOpen = 1.0 - inl.w;
	let swampMirror = inl.z;
	// the sun on the water: under the island's own shadow, the clouds', and near the eye the shadow map's
	var sunLight = frame.sunColor * terrainSunShadowAt( in.P );
#if WATER_CLOUD_SHADOW
	sunLight *= cloudsShadow( pxz );
#endif
#if WATER_SUN_SHADOW
	if ( dist < 120.0 ) { sunLight *= sunShadowHard( in.P ); }
#endif
	// ---- 4. foam: whitecaps where two layers' crests meet; surf running up the depth contours; lace at the sand
	let capTh = mix( 1.28, 0.44, water.caps );
	let capFoam = smoothstep( capTh, capTh + 0.24, crestSum + ( lace - 0.5 ) * 0.3 ) * smoothstep( 0.8, 3.5, colDepth );
	let surfPh = fract( colDepth * 0.36 + water.surfPhase + ( lace - 0.5 ) * 0.1 );
	let surfBand = smoothstep( 0.0, 0.06, surfPh ) * ( 1.0 - smoothstep( 0.06, 0.62, surfPh ) ) * sat( 1.0 - colDepth / 3.6 );
	let wash = 1.0 - smoothstep( 0.0, 0.5, colDepth );
	let shoreFoam = waterFoamCover( sat( ( surfBand * 0.95 + wash * 0.6 ) * water.surf ), lace );
	let foam = sat( max( capFoam * waterFoamCover( 0.75, lace ) * 1.2, shoreFoam ) * inlandOpen * ( 1.0 - swampMirror * 0.9 ) );
	// roughness from the slopes the maps can no longer show at this distance (Cox-Munk: mss = 0.003 + 0.00512 U)
	let mss = ( 0.003 + frame.windSpeed * 0.00512 ) * still;
	let unresolved = sat( log2( foot * 35.0 ) / 9.0 );
	var outCol = vec3f( 0.0 );
	if ( ! below ) {
		// ================================ FROM THE AIR ================================
		// facets that face away are bent to grazing, not flipped (a flipped normal mirrors the sky in a trough)
		let N = normalize( Nup + V * max( -dot( Nup, V ) + 0.03, 0.0 ) );
		let NdV = max( dot( N, V ), 1e-4 );
		let F = waterFresnel( NdV, WATER_IOR );
		let alpha2 = water.roughness * water.roughness + mss * 2.0 * unresolved + foam * 0.2;
		let sigmaUnres = sqrt( mss * unresolved );
		// ---- the sky in the water. Unresolved facets tilt the average reflection toward the higher, darker sky.
		let Rraw = reflect( -V, N );
		let Rup = max( Rraw.y, 0.004 ) + sigmaUnres * 1.3 * ( 1.0 - max( Rraw.y, 0.0 ) );
		let R = normalize( vec3f( Rraw.x, Rup, Rraw.z ) );
		// reflections pointing below the horizon hit other waves: toward a dark sea colour
		let horizonOcc = smoothstep( -0.12, 0.08, Rraw.y );
		var reflCol = mix( frame.horizonColor * 0.35, hookEnvSpecular( R, sat( sqrt( alpha2 ) * 0.9 ) ), horizonOcc );
#if WATER_LAND_REFLECT
		// ---- the land in the water: only rays close to the horizon can meet it, and only where it would show
		if ( Rraw.y < 0.42 && F > 0.045 ) {
			let lr = waterLandReflection( in.P, R, sunLight );
			reflCol = mix( reflCol, lr.rgb, lr.a );
		}
#endif
		// ---- the sun's glint (GGX; the glint is ~1e5 x the sky: clamped to stay inside half floats)
		let H = normalize( L + V );
		let NdL = max( dot( N, L ), 0.0 );
		let spec = waterDGGX( max( dot( N, H ), 0.0 ), alpha2 ) * waterVSmith( NdL, NdV, alpha2 ) * waterFresnel( max( dot( V, H ), 0.0 ), WATER_IOR ) * NdL;
		let sunSpec = sunLight * min( spec, 400.0 );
		// ---- into the water: the refracted view ray (Snell) down to the bed
		let Tr = refract( -V, N, 1.0 / WATER_IOR );
		let Tv = normalize( vec3f( Tr.x, min( Tr.y, -0.08 ), Tr.z ) );
		let Lter = clamp( max( colDepth, 0.0 ) / max( -Tv.y, 0.04 ), 0.0, 400.0 );
		let posV = ( frame.view * vec4f( in.P, 1.0 ) ).xyz;
		// what lies at its end, from the frame's own copy of the opaque scene — if that is behind this surface
		let cEnd = frame.viewProj * vec4f( in.P + Tv * min( Lter, 60.0 ), 1.0 );
		let uvR = vec2f( 0.5, 0.5 ) + cEnd.xy / max( cEnd.w, 1e-4 ) * vec2f( 0.5, -0.5 );
		var uvF = screenUV;
		var dR = 0.0;
		var refracted = false;
		if ( cEnd.w > 0.0 && all( uvR > vec2f( 0.0 ) ) && all( uvR < vec2f( 1.0 ) ) ) {
			let dO = waterSceneDepthAt( uvR );
			if ( posV.z + viewDepth( dO ) > WATER_BEHIND ) { uvF = uvR; dR = dO; refracted = true; }
		}
		if ( ! refracted ) { dR = waterSceneDepthAt( screenUV ); }
		var sceneCol = textureSampleLevel( waterSceneColor, smpLinearClamp, uvF, 0.0 ).rgb;
		// (nothing was drawn there — open ocean beyond the terrain: the deep, not the sky's colour)
		if ( dR <= 0.0 ) { sceneCol = vec3f( 0.0 ); }
		// things standing in front of the bed (hull, rocks, kelp) shorten the path through the water
		// (where nothing was drawn the depth is the far plane's: never trusted to un-project to a finite number)
		let vzR = select( min( viewDepth( max( dR, 1e-9 ) ), 50000.0 ), 50000.0, dR <= 0.0 );
		let qDist = length( waterViewPos( uvF, vzR ) - posV );
		let pathLen = clamp( min( Lter, qDist ), 0.0, 400.0 );
		// ---- the water's own optics: the sea's, or the lake's, river's or marsh's (islands/InlandWater.js)
		let sigA = terrainInlandAbsorption( inl, frame.waterAbsorption );
		let sigS = terrainInlandScattering( inl, frame.waterScattering );
		let sigT = sigA + sigS;
		let Ls = - refract( -L, vec3f( 0.0, 1.0, 0.0 ), 1.0 / WATER_IOR ); // toward the sun, under water
		let muS = max( Ls.y, 0.1 );
		let muV = max( -Tv.y, 0.15 );
		let Tview = exp( -sigT * pathLen );
		// light scattered into the view ray (single scattering of sun and sky, in closed form): at depth z the
		// light is E0 exp( -sigT z / mu ), and along the view ray z = s muV
		let sunIn = sunLight * ( 1.0 - waterFresnel( max( L.y, 0.02 ), WATER_IOR ) );
		let kSun = sigT * ( 1.0 + muV / muS );
		let kAmb = sigT * ( 1.0 + muV / 0.75 );
		let phase = waterPhaseHG( dot( Tv, Ls ), 0.86 ) * 0.7 + ${ f( 0.3 / ( 4 * Math.PI ) ) };
		let bb = sigS * water.backscatter;
		// multiple-scattering boosted backscatter (Gordon: R = 0.33 bb / ( a + bb ))
		let albedoMS = bb * 1.32 / ( sigA + bb );
		let inSun = sunIn * ( sigS * phase + albedoMS * sigT * INV_PI ) * ( 1.0 - exp( -kSun * pathLen ) ) / kSun;
		let inAmb = frame.skyIrradiance * ( sigS * 0.25 + albedoMS * sigT ) * ( 1.0 - exp( -kAmb * pathLen ) ) / kAmb;
		// the sun through thin wave crests: side- and back-lit waves glow green
		let vH = normalize( V.xz + vec2f( 1e-5, 0.0 ) );
		let lH = normalize( L.xz + vec2f( 1e-5, 0.0 ) );
		let back = pow( sat( dot( vH, -lH ) * 0.6 + 0.4 ), 2.5 );
		let crest = sat( in.vs.vWave * 1.4 + waveTex * 0.9 + 0.3 ) * ( sat( ( 1.0 - N.y ) * 4.0 ) + 0.25 );
		let sss = sunLight * vec3f( 0.0072, 0.033, 0.027 ) * ( back * crest * water.sss * smoothstep( 0.0, 0.25, L.y ) * inlandOpen );
		let transmitted = sceneCol * Tview + inSun + inAmb + sss;
		// ---- together. Swamp blackwater is a darker, glassier mirror.
		let Fb = mix( F, clamp( F * 1.45 + 0.11, 0.0, 0.97 ), swampMirror * 0.72 );
		var wcol = mix( transmitted, reflCol, Fb ) + sunSpec * ( 1.0 - swampMirror * 0.35 );
#if SHEET_FRESH
		if ( swampMirror > 0.12 ) {
			wcol = mix( wcol, wcol * vec3f( 0.38, 0.48, 0.36 ), smoothstep( 0.12, 0.65, swampMirror ) * 0.82 );
			// Floating algae: mats of duckweed gathered in the still shallows, thicker along the banks; a mat's
			// fringe breaks up into clumps and single fronds, and a thin olive film lies on the water round it.
			// (The mipmaps of the baked maps do what isle23 weighed by hand: far water shows soft mats.)
			let calm = smoothstep( 0.12, 0.6, swampMirror ) * ( 1.0 - smoothstep( 1.5, 3.9, colDepth ) );
			if ( calm > 0.004 ) {
				let shoreK = 1.0 - smoothstep( 0.25, 2.4, colDepth );
				let aa = foot * 0.1;
				let th = mix( 0.64, 0.575, shoreK );
				let fringe = smoothstep( th - 0.035 - aa, th + 0.075 + aa, fxMat );
				let clump = fxFine.b;
				let cover = smoothstep( 0.98 - fringe * 1.1, 1.22 - fringe * 1.1, clump ) * calm;
				let film = smoothstep( th - 0.12 - aa, th - 0.01 + aa, fxMat ) * ( 1.0 - cover ) * calm;
				let dwLight = sunLight * ( max( L.y, 0.0 ) * 0.7 + 0.18 ) * INV_PI + frame.skyIrradiance * 0.7;
				var matAlb = mix( vec3f( 0.016, 0.042, 0.014 ), vec3f( 0.044, 0.082, 0.022 ), sat( fxMat * 1.3 - 0.2 ) );
				matAlb *= ( 0.78 + 0.38 * clump ) * mix( 0.65, 1.0, smoothstep( 0.25, 0.85, fringe ) );
				wcol = mix( wcol, dwLight * vec3f( 0.022, 0.036, 0.014 ), film * 0.42 );
				wcol = mix( wcol, dwLight * matAlb, cover * 0.92 );
			}
		}
#endif
		// foam: a bright diffuse scatterer under sun and sky
		let foamLit = ( sunLight * ( NdL * 0.75 + 0.25 ) * INV_PI + frame.skyIrradiance * 0.95 ) * 0.85;
		let shaded = mix( wcol, foamLit + sunSpec * 0.05, foam );
		// the water ends on the sand without a hard line: faded in over its last millimetres of depth
		outCol = mix( sceneCol, shaded, smoothstep( 0.0, max( depthFw * 1.5, 0.004 ), colDepth ) );
	} else {
		// ================================ FROM BELOW ================================
		let Nd = - Nup;
		let N = normalize( Nd + V * max( -dot( Nd, V ) + 0.03, 0.0 ) );
		let NdV = max( dot( N, V ), 1e-4 );
		// from water into air: eta = 1 / 1.333
		let F = waterFresnel( NdV, 1.0 / WATER_IOR );
		let Tt = refract( -V, N, WATER_IOR );
		let Td = normalize( select( vec3f( 0.0, 1.0, 0.0 ), Tt, dot( Tt, Tt ) > 0.5 ) );
		// the sky through Snell's window, and the sun in it (bounded: it must not bloom through the murk)
		let sunDot = sat( dot( Td, L ) );
		let through0 = hookEnvSpecular( vec3f( Td.x, max( Td.y, 0.02 ), Td.z ), 0.05 ) + sunLight * ( pow( sunDot, 900.0 ) * 24.0 + pow( sunDot, 48.0 ) * 0.45 );
		var through = min( through0, vec3f( 60.0 ) );
		// what stands above the water, seen through the window
		let dC = waterSceneDepthAt( screenUV );
		let posV = ( frame.view * vec4f( in.P, 1.0 ) ).xyz;
		if ( dC > 0.0 && posV.z + viewDepth( dC ) > 0.0 ) {
			through = textureSampleLevel( waterSceneColor, smpLinearClamp, clamp( screenUV + N.xz * 0.02, vec2f( 0.0 ), vec2f( 1.0 ) ), 0.0 ).rgb;
		}
		// total internal reflection mirrors the lit body of the water: the very colour the murk fades to
		let deepCol = murkTint( reflect( -V, N ) );
		let foamUnder = ( frame.skyIrradiance + sunLight * 0.5 ) * 0.25;
		outCol = mix( through * ( 1.0 - F ) + deepCol * F, foamUnder, foam * 0.7 );
	}
	r.color = vec4f( min( outCol, vec3f( 16000.0 ) ), 1.0 );
	// the water mask (SceneRenderer): ( seen from below, a water surface is the visible surface )
	r.mask = vec4f( select( 0.0, 1.0, below ), 1.0, 0.0, 1.0 );
`;
// What both sheets share: ONE uniform block (the swell, the layers, the sea state — written each frame by
// WaterSheets.update) and ONE module (the code above and its textures).
//   terrainGPU     the terrain's GPU side: its height texture carries the ground and the fresh waters' weights
//   sceneRenderer  its opaque colour / depth copy is what is seen through the water; its hull mask keeps the
//                  sea out of the boat
//   clouds         optional: their shadow on the water
//   quality        'light' | 'balanced' | 'high'
export function createWaterShared( { terrainGPU, sceneRenderer, clouds = null, quality = 'balanced' } ) {
	const tier = WATER_TIERS[ quality ] || WATER_TIERS.balanced;
	const tex = getWaterTextures();
	const v4 = () => new Vector4( 0, 0, 0, 0 );
	const params = new UniformBlock( 'WaterParams', {
		swell0: [ 'vec4f', v4() ], swell1: [ 'vec4f', v4() ], swell2: [ 'vec4f', v4() ],
		layer0: [ 'vec4f', v4() ], layer1: [ 'vec4f', v4() ], layer2: [ 'vec4f', v4() ],
		layerOff01: [ 'vec4f', v4() ], layerOff2: [ 'vec4f', v4() ],
		fresh0: [ 'vec4f', v4() ], fresh1: [ 'vec4f', v4() ], freshOff: [ 'vec4f', v4() ],
		foamDrift: [ 'vec2f', new Vector2() ],
		waveNear: [ 'f32', SEA_WAVE_NEAR ],
		waveFar: [ 'f32', SEA_WAVE_FAR ],
		caps: [ 'f32', 0.25 ], // whitecaps: 0 none .. 1 a gale's
		surf: [ 'f32', 0.55 ], // surf at the beach
		surfPhase: [ 'f32', 0 ],
		roughness: [ 'f32', 0.035 ],
		sss: [ 'f32', 1 ],
		backscatter: [ 'f32', 0.035 ],
		hullActive: [ 'f32', 0 ],
	}, { label: 'water' } );
	// the renderer's own { value } handle drives the hull switch (set just before the water pass)
	if ( sceneRenderer.hullMaskActive ) params.fields.hullActive = sceneRenderer.hullMaskActive;
	const cloudsOn = !! ( tier.cloudShadow && clouds && clouds.module );
	const module = new ShaderModule( {
		name: 'waterSheet',
		deps: [ commonModule, shadowModule, terrainGPU.module, waterFxModule(), ...( cloudsOn ? [ clouds.module ] : [] ) ],
		uniforms: params,
		uniformName: 'water',
		bindings: {
			waterWaveTex: { texture: tex.wave },
			waterSceneColor: { texture: sceneRenderer.opaqueCopy.texture },
			waterSceneDepth: { texture: sceneRenderer.opaqueCopy.depthTexture, sampleType: 'unfilterable-float' },
			waterHullMask: { texture: sceneRenderer.hullMaskRT.texture, sampleType: 'unfilterable-float' },
		},
		code: WATER_WGSL,
	} );
	return { params, module, tier, cloudsOn, textures: tex };
}
// shared: createWaterShared()'s. fresh: false for the sea sheet, true for the lakes', rivers' and marshes'.
export function createSheetMaterial( { shared, fresh = false } ) {
	const { tier } = shared;
	return new Material( {
		name: fresh ? 'freshSheet' : 'seaSheet',
		modules: [ shared.module ],
		lit: false, // shaded here, whole
		side: 'double', // the back side is the surface seen from under water
		transparent: false, // it draws what is behind it itself, from the frame's opaque copy: no blending
		depthWrite: true,
		varyings: { vWave: 'f32' },
		defines: {
			IS_WATER: 1,
			NO_GROUND_BOUNCE: 1,
			SHEET_FRESH: fresh ? 1 : 0,
			WATER_LAYERS: tier.layers,
			WATER_LAND_REFLECT: tier.landReflect,
			WATER_CLOUD_SHADOW: shared.cloudsOn ? 1 : 0,
			WATER_SUN_SHADOW: tier.sunShadow,
		},
		vertex: VERTEX,
		output: OUTPUT.replace( /\bWATER_SMP\b/g, tier.sampler ),
	} );
}
