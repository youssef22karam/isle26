// Water: the surfaces, and the state of the water round the eye. Two draw calls, no pass and no target of its own.
//
//   the sea      ONE flat sheet at sea level that follows the camera (a fan of rings round the eye, fine near it
//                and coarse far away). One draw call.
//   fresh water  every lake, river and marsh as its own flat sheet at ITS OWN water level — the level field of
//                the hydrology data (data.fLevel) — all of them merged into ONE mesh. One more draw call for
//                however many bodies there are; rebuilt when the terrain window moves.
//   the waves    nothing is simulated. Each frame a few numbers are written into one small uniform block: the
//                phases of the swell's three sine trains and where the three layers of the baked wind sea
//                (WaterBake.js) have slid to — by the wind's direction and speed and the sea-state controls.
//                They are worked out here in double precision and wrapped, so the surface neither jumps when the
//                floating origin moves nor loses its sharpness far from the world's origin.
//   surfaceAt()  the processor's copy of the swell the vertex shader draws: height and slope of the water at a
//                place. The swimmer and the boat ride it (WaterQuery.js) and the eye is judged by it.
//   the eye      each frame: whose water is over the camera (the bodies' own type weights, the very ones the
//                shaders read), where its surface is, and whether the eye is under it. That drives the frame's
//                cameraUnderwater switch and the murk every shader fades into: its colour (blue-green in the
//                sea, greener to browner in fresh water, darker with depth), what it takes from each colour
//                channel on the way, and how it glows toward the sun.
//
// The murk's distances are not chosen here: they are bound to the kelp generation radius (marine/SeakelpMath.js).
import { Mesh } from '../engine/scene/Mesh.js';
import { BufferGeometry, Float32BufferAttribute } from '../engine/geometry/index.js';
import { LAYERS } from '../engine/render/SceneRenderer.js';
import { FrameUniforms, G } from '../engine/render/Frame.js';
import { inlandWeights } from '../islands/InlandWater.js';
import { KELP_TIERS, MURK_START, MURK_END } from '../marine/SeakelpMath.js';
import {
	createWaterShared, createSheetMaterial, SWELL_TRAINS, SWELL_SPEED, SEA_LAYERS, FRESH_LAYERS, STILL, SHOAL_MIN, SHOAL_FROM, SHOAL_DEEP,
} from './SheetMaterial.js';
// ---- the sea sheet's mesh
const SEA_SPOKES = 96; // vertices round each ring
const SEA_FIRST_RING = 0.75; // m
const SEA_GROWTH_NEAR = 1.07; // each ring is this much wider than the last, out to SEA_NEAR ...
const SEA_NEAR = 160; // m
const SEA_GROWTH_FAR = 1.24; // ... and this much wider beyond it, where the sheet lies flat
// ---- the fresh sheets' mesh
const CELL = 4; // window texels per sheet cell (8 m cells at the window's 2 m texel)
const MARGIN = 2; // cells a body's sheet reaches past its own cells: covers the smoothed weights' edge
const SAME_LEVEL = 0.05; // m: cells within this of each other's level are one body's flat sheet
const SHEET_ORDER = - 20; // both sheets draw before the other late things (air motes, glass)
// ---- the murk each water fades into (scene units at full day, just under the surface)
const MURK = {
	sea: [ 0.030, 0.150, 0.175 ],
	lake: [ 0.055, 0.150, 0.090 ],
	river: [ 0.090, 0.140, 0.068 ],
	swamp: [ 0.125, 0.105, 0.045 ],
};
// ---- what a metre of each water takes from the colours of what is seen through it, before the murk closes in
// (red goes first in the sea, blue in the stained fresh waters): the cast of things a few metres off
const MURK_ABS = {
	sea: [ 0.085, 0.016, 0.006 ],
	lake: [ 0.070, 0.018, 0.030 ],
	river: [ 0.060, 0.036, 0.075 ],
	swamp: [ 0.080, 0.062, 0.125 ],
};
// how strongly each water glows toward the sun (the forward lobe of its scattering)
const MURK_GLOW = { sea: 0.85, lake: 0.7, river: 0.45, swamp: 0.3 };
const TAU = Math.PI * 2;
const fract = ( x ) => x - Math.floor( x );
const clamp = ( x, a, b ) => Math.min( b, Math.max( a, x ) );
const sstep = ( a, b, x ) => { const t = clamp( ( x - a ) / ( b - a ), 0, 1 ); return t * t * ( 3 - 2 * t ); };
// kn body codes that are inland water: 2 lake, 3 river, 4 tributary channel, 5 swamp, 6 estuary
const isFresh = ( b ) => b >= 2 && b <= 6;
// One flat fan of rings round the origin, out to `reach` metres. 1 + rings * spokes vertices.
function buildSeaGeometry( reach ) {
	const radii = [];
	for ( let r = SEA_FIRST_RING; r < reach; r *= r < SEA_NEAR ? SEA_GROWTH_NEAR : SEA_GROWTH_FAR ) radii.push( r );
	radii.push( reach );
	const S = SEA_SPOKES;
	const pos = new Float32Array( ( 1 + radii.length * S ) * 3 );
	for ( let k = 0; k < radii.length; k ++ ) for ( let s = 0; s < S; s ++ ) {
		const a = s / S * Math.PI * 2, o = ( 1 + k * S + s ) * 3;
		pos[ o ] = Math.cos( a ) * radii[ k ];
		pos[ o + 2 ] = Math.sin( a ) * radii[ k ];
	}
	const idx = [];
	for ( let s = 0; s < S; s ++ ) idx.push( 0, 1 + ( s + 1 ) % S, 1 + s );
	for ( let k = 0; k + 1 < radii.length; k ++ ) for ( let s = 0; s < S; s ++ ) {
		const a = 1 + k * S + s, b = 1 + k * S + ( s + 1 ) % S, c = a + S, d = b + S;
		idx.push( a, b, c, b, d, c );
	}
	const geo = new BufferGeometry();
	geo.setAttribute( 'position', new Float32BufferAttribute( pos, 3 ) );
	geo.setIndex( idx );
	geo.computeBoundingSphere();
	return geo;
}
// Every lake, river and marsh of the terrain window as a flat sheet at its own level, merged into one geometry.
// A body is a run of connected cells of one kind (lake / river / marsh) at one level; its level is the mean of
// the hydrology level field over its texels. Each cell belongs to exactly one body, so no two sheets overlap.
function buildFreshGeometry( data ) {
	const res = data.res, n = Math.floor( res / CELL ), body = data.fBody, level = data.fLevel;
	const count = new Uint16Array( n * n ), sum = new Float32Array( n * n ), kind = new Uint8Array( n * n );
	for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
		let c = 0, s = 0, lake = 0, river = 0, swamp = 0;
		for ( let v = 0; v < CELL; v ++ ) {
			const row = ( j * CELL + v ) * res + i * CELL;
			for ( let u = 0; u < CELL; u ++ ) {
				const b = body[ row + u ];
				if ( ! isFresh( b ) ) continue;
				c ++;
				s += level[ row + u ];
				if ( b === 2 ) lake ++; else if ( b === 5 ) swamp ++; else river ++;
			}
		}
		if ( ! c ) continue;
		const q = j * n + i;
		count[ q ] = c;
		sum[ q ] = s;
		kind[ q ] = lake >= river && lake >= swamp ? 1 : river >= swamp ? 2 : 3;
	}
	// the bodies: flood fill over cells of one kind and one level
	const owner = new Int32Array( n * n ).fill( - 1 ), bodies = [], stack = [];
	for ( let q0 = 0; q0 < n * n; q0 ++ ) {
		if ( ! count[ q0 ] || owner[ q0 ] >= 0 ) continue;
		const id = bodies.length, k0 = kind[ q0 ], l0 = sum[ q0 ] / count[ q0 ];
		let cells = 0, texels = 0, total = 0;
		owner[ q0 ] = id;
		stack.push( q0 );
		while ( stack.length ) {
			const q = stack.pop(), i = q % n, j = ( q - i ) / n;
			cells ++;
			texels += count[ q ];
			total += sum[ q ];
			for ( let dj = - 1; dj <= 1; dj ++ ) for ( let di = - 1; di <= 1; di ++ ) {
				const ii = i + di, jj = j + dj;
				if ( ii < 0 || jj < 0 || ii >= n || jj >= n ) continue;
				const p = jj * n + ii;
				if ( owner[ p ] >= 0 || ! count[ p ] || kind[ p ] !== k0 || Math.abs( sum[ p ] / count[ p ] - l0 ) > SAME_LEVEL ) continue;
				owner[ p ] = id;
				stack.push( p );
			}
		}
		bodies.push( { kind: k0 === 1 ? 'lake' : k0 === 2 ? 'river' : 'marsh', level: total / texels, cells } );
	}
	// each sheet reaches a little past its body's own cells: the smoothed weights (and so the drawn water) do
	for ( let m = 0; m < MARGIN; m ++ ) {
		const grown = [];
		for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
			if ( owner[ j * n + i ] >= 0 ) continue;
			let o = - 1;
			for ( let dj = - 1; dj <= 1 && o < 0; dj ++ ) for ( let di = - 1; di <= 1 && o < 0; di ++ ) {
				const ii = i + di, jj = j + dj;
				if ( ii >= 0 && jj >= 0 && ii < n && jj < n ) o = owner[ jj * n + ii ];
			}
			if ( o >= 0 ) grown.push( j * n + i, o );
		}
		for ( let a = 0; a < grown.length; a += 2 ) owner[ grown[ a ] ] = grown[ a + 1 ];
	}
	// one quad per cell at its body's level; vertices shared within a body, so each body is one flat sheet
	const pos = [], idx = [], seen = new Map(), W = n + 1;
	const size = CELL * data.texel, origin = data.origin;
	const vertex = ( id, i, j ) => {
		const key = ( id * W + j ) * W + i;
		let v = seen.get( key );
		if ( v === undefined ) {
			v = pos.length / 3;
			seen.set( key, v );
			pos.push( origin + i * size, bodies[ id ].level, origin + j * size );
		}
		return v;
	};
	let quads = 0;
	for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
		const id = owner[ j * n + i ];
		if ( id < 0 ) continue;
		const a = vertex( id, i, j ), b = vertex( id, i + 1, j ), c = vertex( id, i, j + 1 ), d = vertex( id, i + 1, j + 1 );
		idx.push( a, c, b, b, c, d );
		quads ++;
	}
	// no fresh water in this window: one empty triangle keeps the mesh (and its pipeline) alive, hidden
	if ( ! quads ) { pos.push( 0, 0, 0, 0, 0, 0, 0, 0, 0 ); idx.push( 0, 1, 2 ); }
	const geo = new BufferGeometry();
	geo.setAttribute( 'position', new Float32BufferAttribute( pos, 3 ) );
	geo.setIndex( idx );
	geo.computeBoundingSphere();
	return { geo, quads, bodies };
}
// The bodies' type weights at a local place: lake, river, swamp and their clamped sum — bilinear over the packed
// window texels, the same arithmetic as the shaders' terrainInland() on the same numbers.
function sampleWeights( data, x, z, out ) {
	out.lake = out.river = out.swamp = out.w = 0;
	const P = inlandWeights(), res = data.res;
	if ( ! P || P.length !== res * res * 4 ) return out;
	if ( x < data.origin || z < data.origin || x > data.origin + data.size || z > data.origin + data.size ) return out;
	const fx = Math.min( Math.max( ( x - data.origin ) / data.size * res - 0.5, 0 ), res - 1.001 );
	const fz = Math.min( Math.max( ( z - data.origin ) / data.size * res - 0.5, 0 ), res - 1.001 );
	const ix = Math.floor( fx ), iz = Math.floor( fz ), tx = fx - ix, tz = fz - iz;
	const a = ( iz * res + ix ) * 4, b = a + 4, c = a + res * 4, d = c + 4;
	const at = ( o ) => ( P[ a + o ] * ( 1 - tx ) + P[ b + o ] * tx ) * ( 1 - tz ) + ( P[ c + o ] * ( 1 - tx ) + P[ d + o ] * tx ) * tz;
	out.lake = at( 1 );
	out.river = at( 2 );
	out.swamp = at( 3 );
	out.w = Math.min( 1, Math.max( 0, out.lake + out.river + out.swamp ) );
	return out;
}
// the hydrology level field at a local place (nearest window texel)
function levelAt( data, x, z ) {
	const res = data.res;
	const i = Math.min( res - 1, Math.max( 0, Math.floor( ( x - data.origin ) / data.texel ) ) );
	const j = Math.min( res - 1, Math.max( 0, Math.floor( ( z - data.origin ) / data.texel ) ) );
	return data.fLevel[ j * res + i ] || 0;
}
export class WaterSheets {
	// scene: the scene; data: the terrain window (ArchipelagoData); terrainGPU: its GPU side; camera: for its far
	// plane; sceneRenderer: its opaque copy is what is seen through the water; clouds: their shadow on it (optional);
	// quality: 'light' | 'balanced' | 'high'
	constructor( { scene, data, terrainGPU, camera, sceneRenderer, clouds = null, quality = 'balanced' } ) {
		this.data = data;
		const kelpTier = KELP_TIERS[ quality ] || KELP_TIERS.balanced;
		this.murkStart = kelpTier.murkStart ?? MURK_START;
		this.murkEnd = kelpTier.murkEnd ?? MURK_END;
		const shared = this.shared = createWaterShared( { terrainGPU, sceneRenderer, clouds, quality } );
		this.params = shared.params;
		// ---- the sea: one sheet, one draw call
		const reach = Math.min( Math.max( ( camera && camera.far ) || 20000, 2000 ), 60000 ) * 0.98;
		this.seaMaterial = createSheetMaterial( { shared, fresh: false } );
		this.sea = new Mesh( buildSeaGeometry( reach ), this.seaMaterial );
		this.sea.name = 'SeaSheet';
		this.sea.frustumCulled = false; // it is always round the eye
		this.sea.castShadow = false;
		this.sea.receiveShadow = false;
		this.sea.renderOrder = SHEET_ORDER + 1;
		this.sea.layers.set( LAYERS.WATER ); // drawn in the scene's late pass, after the opaque copy is made
		scene.add( this.sea );
		// ---- every lake, river and marsh: one merged mesh, one more draw call
		const built = buildFreshGeometry( data );
		this.freshMaterial = createSheetMaterial( { shared, fresh: true } );
		this.fresh = new Mesh( built.geo, this.freshMaterial );
		this.fresh.name = 'FreshSheets';
		this.fresh.castShadow = false;
		this.fresh.receiveShadow = false;
		this.fresh.renderOrder = SHEET_ORDER;
		this.fresh.layers.set( LAYERS.WATER );
		this.fresh.visible = built.quads > 0;
		this.bodies = built.bodies;
		this.freshQuads = built.quads;
		scene.add( this.fresh );
		// ---- the sea state. The HUD's weather controls (islands/EnvControls.js) write into objects shaped like
		// isle23's ocean FFT and shore-wave systems; these are those shapes, and _advance() reads them.
		this.seaState = {
			local: { windSpeed: 7, windDirection: 0, fetch: 120 },
			swell: { scale: 0.48 },
			choppiness: { value: 0.9 },
			foamBias: { value: 0.55 },
			foamDecay: { value: 0.5 },
			updateSpectrumUniforms() {},
		};
		this.shoreState = { amplitude: { value: 0.34 }, period: { value: 9 }, gamma: { value: 0.8 }, curl: { value: 0.5 } };
		// the swell's trains as surfaceAt() reads them, and where everything has run to
		this.swell = SWELL_TRAINS.map( () => ( { kx: 0, kz: 0, phase: 0, amp: 0 } ) );
		this.swellAmp = 0;
		this._swellT = SWELL_TRAINS.map( ( t, i ) => i * 1.7 );
		this._seaScroll = SEA_LAYERS.map( ( l, i ) => i * 0.37 );
		this._freshScroll = FRESH_LAYERS.map( ( l, i ) => i * 0.53 );
		this._foamX = 0;
		this._foamZ = 0;
		this._surfT = 0;
		this._w = { lake: 0, river: 0, swamp: 0, w: 0 };
		this._s = {};
		// the water over the eye (see update)
		this.eye = { wet: false, under: false, surface: 0, level: 0, depth: 0, lake: 0, river: 0, swamp: 0, w: 0 };
		this._advance( 0 );
	}
	// the terrain window moved (a floating-origin shift refilled it): lay the fresh sheets out again
	rebuild() {
		const built = buildFreshGeometry( this.data );
		const old = this.fresh.geometry;
		this.fresh.geometry = built.geo;
		this.fresh.visible = built.quads > 0;
		this.bodies = built.bodies;
		this.freshQuads = built.quads;
		if ( old ) old.dispose();
	}
	// The whole of the water's motion, each frame: a few numbers into the shared uniform block.
	_advance( dt ) {
		const U = this.params.fields, S = this.seaState, data = this.data;
		const wind = G.windDir.value, speed = G.windSpeed.value || 0;
		const wa = Math.atan2( wind.y, wind.x );
		// the floating origin: the waves are a function of the true (virtual) place
		const ox = data.offsetX || 0, oz = data.offsetZ || 0;
		// ---- the swell: taller with the Swell control, the wind and the fetch
		const amp = clamp( ( 0.05 + 0.4 * S.swell.scale + 0.012 * speed ) * ( 0.85 + 0.15 * Math.min( 1, S.local.fetch / 300 ) ), 0.03, 1.2 );
		this.swellAmp = amp;
		SWELL_TRAINS.forEach( ( T, i ) => {
			const a = wa + T.angle, k = TAU / T.length, kx = Math.cos( a ) * k, kz = Math.sin( a ) * k;
			this._swellT[ i ] = ( this._swellT[ i ] + Math.sqrt( 9.81 * k ) * SWELL_SPEED * dt ) % TAU;
			const s = this.swell[ i ];
			s.kx = kx;
			s.kz = kz;
			// sin( k . ( p + origin ) - omega t ): runs downwind
			s.phase = fract( ( kx * ox + kz * oz ) / TAU ) * TAU - this._swellT[ i ];
			s.amp = T.share * amp;
			U[ 'swell' + i ].value.set( kx, kz, s.phase, s.amp );
		} );
		// ---- the layers of the baked wind sea: steeper and faster with the wind
		const drift = 0.75 + speed * 0.035;
		const layer = ( L, i, scroll, gain ) => {
			const a = wa + L.angle, c = Math.cos( a ), s = Math.sin( a ), inv = 1 / L.tile;
			scroll[ i ] = fract( scroll[ i ] + L.speed * drift * dt * inv );
			// uv = R( a ) ( p + origin ) / tile - scroll: the pattern slides toward +u, downwind
			return [ c, s, inv, L.gain * gain, fract( ( c * ox + s * oz ) * inv - scroll[ i ] ), fract( ( c * oz - s * ox ) * inv ) ];
		};
		const seaGain = clamp( 0.45 + speed / 11, 0.45, 2.0 ) * clamp( S.choppiness.value, 0.5, 1.4 );
		const sea = SEA_LAYERS.map( ( L, i ) => layer( L, i, this._seaScroll, seaGain ) );
		sea.forEach( ( l, i ) => U[ 'layer' + i ].value.set( l[ 0 ], l[ 1 ], l[ 2 ], l[ 3 ] ) );
		U.layerOff01.value.set( sea[ 0 ][ 4 ], sea[ 0 ][ 5 ], sea[ 1 ][ 4 ], sea[ 1 ][ 5 ] );
		U.layerOff2.value.set( sea[ 2 ][ 4 ], sea[ 2 ][ 5 ], 0, 0 );
		const freshGain = clamp( 0.6 + speed / 14, 0.6, 1.6 );
		const fresh = FRESH_LAYERS.map( ( L, i ) => layer( L, i, this._freshScroll, freshGain ) );
		fresh.forEach( ( l, i ) => U[ 'fresh' + i ].value.set( l[ 0 ], l[ 1 ], l[ 2 ], l[ 3 ] ) );
		U.freshOff.value.set( fresh[ 0 ][ 4 ], fresh[ 0 ][ 5 ], fresh[ 1 ][ 4 ], fresh[ 1 ][ 5 ] );
		// ---- foam: the lace drifts downwind (its 12.8 m tile divides the origin's 256 m steps: it stays put);
		// whitecaps by the Whitecaps control and the wind; the surf by the Surf control and its period
		this._foamX = fract( this._foamX - wind.x * ( 0.12 + speed * 0.018 ) * dt / 12.8 );
		this._foamZ = fract( this._foamZ - wind.y * ( 0.12 + speed * 0.018 ) * dt / 12.8 );
		U.foamDrift.value.set( this._foamX, this._foamZ );
		U.caps.value = clamp( ( S.foamBias.value - 0.45 ) / 0.33, 0, 1 );
		U.surf.value = clamp( this.shoreState.amplitude.value * 1.7, 0, 1.6 );
		this._surfT = fract( this._surfT + dt / Math.max( 3, this.shoreState.period.value * 1.25 ) );
		U.surfPhase.value = this._surfT;
	}
	// The water's surface at a local place: its height, its unit normal's x and z, the still level and the depth
	// of water there. Term for term the swell the vertex shader draws (SheetMaterial.js: waterSwell, waterSwellAmp).
	surfaceAt( x, z, out = {} ) {
		const data = this.data, w = sampleWeights( data, x, z, this._w );
		const level = w.w > 0.5 ? levelAt( data, x, z ) : ( G.seaLevel.value || 0 );
		const depth = level - data.heightAt( x, z );
		const D = STILL.disp, sum = Math.max( w.lake + w.river + w.swamp, 1e-3 );
		const still = 1 + ( ( w.lake * D.lake + w.river * D.river + w.swamp * D.swamp ) / sum - 1 ) * w.w;
		const amp = ( SHOAL_MIN + ( 1 - SHOAL_MIN ) * sstep( SHOAL_FROM, SHOAL_DEEP, depth ) ) * still;
		let h = 0, gx = 0, gz = 0;
		for ( const s of this.swell ) {
			const ph = x * s.kx + z * s.kz + s.phase, c = s.amp * Math.cos( ph );
			h += s.amp * Math.sin( ph );
			gx += c * s.kx;
			gz += c * s.kz;
		}
		gx *= amp;
		gz *= amp;
		const inv = 1 / Math.hypot( gx, 1, gz );
		out.height = level + h * amp;
		out.nx = - gx * inv;
		out.nz = - gz * inv;
		out.level = level;
		out.depth = depth;
		return out;
	}
	// Each frame, after the camera has moved: the waves run on, the sea sheet follows the eye, and the water over
	// the eye is worked out. Returns { wet, under, surface, level, depth, lake, river, swamp, w } and writes the
	// frame's murk fields.
	update( dt, camera ) {
		this._advance( dt );
		const data = this.data, cam = camera.position, eye = this.eye;
		const seaLevel = G.seaLevel.value || 0;
		this.sea.position.set( cam.x, seaLevel, cam.z );
		// ---- whose water is over the eye, where is its surface, and is the eye under it?
		sampleWeights( data, cam.x, cam.z, eye );
		const s = this.surfaceAt( cam.x, cam.z, this._s );
		eye.level = s.level;
		eye.surface = s.height;
		eye.wet = s.depth > 0;
		// a few centimetres of give, so an eye right at the surface does not flicker between the two states
		eye.under = eye.wet && cam.y < eye.surface + ( eye.under ? 0.04 : - 0.04 );
		eye.depth = eye.under ? Math.max( 0, eye.surface - cam.y ) : 0;
		// ---- the murk of that water, by the same weights; its distances from the kelp radius
		const F = FrameUniforms.fields;
		const night = G.night.value || 0;
		const day = Math.max( 0.14, 1 - night * 0.84 ); // the kelp world's own day factor
		const k = eye.w / Math.max( eye.lake + eye.river + eye.swamp, 1e-3 );
		const of = ( T, i ) => T.sea[ i ] * ( 1 - eye.w ) + ( eye.lake * T.lake[ i ] + eye.river * T.river[ i ] + eye.swamp * T.swamp[ i ] ) * k;
		// daylight dies with depth: the water darkens as the eye goes down
		const dim = day * ( 0.34 + 0.66 * Math.exp( - eye.depth * 0.05 ) );
		F.murkColor.value.setRGB( of( MURK, 0 ) * dim, of( MURK, 1 ) * dim, of( MURK, 2 ) * dim );
		F.murkAbs.value.set( of( MURK_ABS, 0 ), of( MURK_ABS, 1 ), of( MURK_ABS, 2 ) );
		const sunUp = sstep( 0.02, 0.3, G.sunDir.value.y ) * ( 1 - night );
		F.murkGlow.value = ( MURK_GLOW.sea * ( 1 - eye.w ) + ( eye.lake * MURK_GLOW.lake + eye.river * MURK_GLOW.river + eye.swamp * MURK_GLOW.swamp ) * k ) * sunUp;
		F.murkStart.value = this.murkStart;
		F.murkEnd.value = this.murkEnd;
		F.murkLevel.value = eye.surface;
		return eye;
	}
	// what is drawn: for the summary and the console (window.__islands.water.stats())
	stats() {
		const tris = ( m ) => ( m.visible && m.geometry.index ? m.geometry.index.count / 3 : 0 );
		return {
			drawCalls: 1 + ( this.fresh.visible ? 1 : 0 ), seaTriangles: tris( this.sea ), freshBodies: this.bodies.length, freshTriangles: tris( this.fresh ),
			bakeMs: this.shared.textures.ms, baked: this.shared.textures.stats, swellAmp: this.swellAmp, tier: this.shared.tier,
		};
	}
}
