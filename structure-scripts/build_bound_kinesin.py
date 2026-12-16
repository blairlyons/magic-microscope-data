"""
Run in ChimeraX with:  runscript [full path to]/build_bound_kinesin.py [full path to]/coiled_coil.pdb [full output path to]/bound_kinesin.cif
(coiled coil should be generated with 168 residues)
"""

import sys
import os
import numpy as np
from chimerax.core.commands import run, AtomSpecArg
from chimerax.geometry import align_points
from pathlib import Path


MT_PDB = "6DPV"
MT_TUB_B_BOUND_CHAIN = "B"
MT_TUB_A_CHAIN = "A"
MT_TUB_B_RING_NEIGHBOR_CHAIN = "D"
MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN = "H"

BOUND_KIN_PDB = "3J8Y"
BOUND_KIN_TUB_B_CHAIN = "B"
BOUND_KIN_MOTOR_CHAIN = "K"

COMBINED_ID = "5"

FREE_KIN_PDB = "3KIN"
FREE_KIN_ALIGN_CHAIN = "A"
FREE_KIN_DELETE_CHAIN = "C"
FREE_KIN_COIL_CHAIN1 = "D"
FREE_KIN_COIL_CHAIN2 = "B"
FIRST_RESIDUE_FREE_KIN_COIL_CHAIN = 339

COILED_COIL_FILE_PATH = Path( sys.argv[1] )
COILED_COIL_CHAIN1 = "A"
COILED_COIL_CHAIN2 = "B"

SAVE_PATH = Path( sys.argv[2] )

log = session.logger.info


def open_model (spec):
    models = run( session, f"open {spec}" )
    return models[0]

def load_local_file (file_path):
    path = os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), file_path )
    return open_model( f'"{path}"' )

def load_models ():
    microtubule = open_model( MT_PDB )
    bound_kinesin = open_model( BOUND_KIN_PDB )
    free_kinesin = open_model( FREE_KIN_PDB )
    coiled_coil = load_local_file( COILED_COIL_FILE_PATH )
    return microtubule.id_string, bound_kinesin.id_string, free_kinesin.id_string, coiled_coil.id_string

def align_kinesin (microtubule_id, bound_kinesin_id, free_kinesin_id, coiled_coil_id):
    run( session, f"matchmaker #{bound_kinesin_id}/{BOUND_KIN_TUB_B_CHAIN} to #{microtubule_id}/{MT_TUB_B_BOUND_CHAIN} pairing ss")
    run( session, f"matchmaker #{free_kinesin_id}/{FREE_KIN_ALIGN_CHAIN} to #{bound_kinesin_id}/{BOUND_KIN_MOTOR_CHAIN} pairing ss")
    start = FIRST_RESIDUE_FREE_KIN_COIL_CHAIN
    end = FIRST_RESIDUE_FREE_KIN_COIL_CHAIN + 13
    *_, coil_transform = run( session, f"align #{coiled_coil_id}/{COILED_COIL_CHAIN1}:1-14@CA #{coiled_coil_id}/{COILED_COIL_CHAIN2}:1-14@CA"
        + f" toAtoms #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN1}:{start}-{end}@CA #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN2}:{start}-{end}@CA"
    )
    return coil_transform.z_axis()

def prune_and_combine (microtubule_id, bound_kinesin_id):
    run( session, f"delete #{bound_kinesin_id}" )
    run( session, f"delete #{free_kinesin_id}/{FREE_KIN_DELETE_CHAIN}" )
    run( session, f"delete #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN1} & ::number<{FIRST_RESIDUE_FREE_KIN_COIL_CHAIN}" )
    keep_mt = f"{MT_TUB_A_CHAIN},{MT_TUB_B_BOUND_CHAIN},{MT_TUB_B_RING_NEIGHBOR_CHAIN},{MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN}"
    run( session, f"delete #{microtubule_id} & ~#{microtubule_id}/{keep_mt}" )
    run( session, f"combine #{microtubule_id},{free_kinesin_id},{coiled_coil_id} modelId {COMBINED_ID} name bound_kinesin" )
    run( session, f"delete #{free_kinesin_id}" )
    run( session, f"delete #{microtubule_id}" )


run( session, "close session" )
microtubule_id, bound_kinesin_id, free_kinesin_id, coiled_coil_id = load_models()
coiled_coil_axis = align_kinesin( microtubule_id, bound_kinesin_id, free_kinesin_id, coiled_coil_id )
prune_and_combine( microtubule_id, bound_kinesin_id )


def coords (spec):
    return AtomSpecArg.parse( spec, session )[0].evaluate( session ).atoms.scene_coords

def calculate_tangent (ref_tub_b):
    neighbor_tub_b = coords( f"#{COMBINED_ID}/{MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN}@CA" )
    tangent = neighbor_tub_b.mean( axis=0 ) - ref_tub_b.mean( axis=0 )
    return tangent

def calculate_normal (ref_tub_b):
    neighbor_tub_b = coords( f"#{COMBINED_ID}/{MT_TUB_B_RING_NEIGHBOR_CHAIN}@CA" )
    ref_to_neighbor, _ = align_points( ref_tub_b, neighbor_tub_b )
    mt_axis_direction, mt_axis_point, angle_degrees, _ = ref_to_neighbor.axis_center_angle_shift()
    log( f"angle = {(360. / angle_degrees)} =? ~13 deg" )
    ref_tub_b_center = ref_tub_b.mean( axis=0 )
    axis_to_ref_tub_b = ref_tub_b_center - mt_axis_point
    normal = axis_to_ref_tub_b - np.matmul( axis_to_ref_tub_b, mt_axis_direction ) * mt_axis_direction
    return normal / np.linalg.norm( normal )


ref_tub_b = coords( f"#{COMBINED_ID}/{MT_TUB_B_BOUND_CHAIN}@CA" )
tangent = calculate_tangent( ref_tub_b )
inter_tub_b_dist = np.linalg.norm( tangent )
tangent = tangent / inter_tub_b_dist
normal = calculate_normal( ref_tub_b )
run( session, f"save {SAVE_PATH} models #{COMBINED_ID}" )


def fmt (v):
    return "(" + ", ".join( f"{x:.3f}" for x in v ) + ")"


log( f"Saved to {SAVE_PATH}" )
log( f"tangent = {fmt( tangent )}" )
log( f"normal  = {fmt( normal )}" )
log( f"filament distance tubB to tubB = {inter_tub_b_dist}" )
log( f"coiled coil axis direction = {fmt( coiled_coil_axis )}" )