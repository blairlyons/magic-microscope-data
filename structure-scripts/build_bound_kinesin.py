"""
Run in ChimeraX with:  
    runscript [full path to]/build_bound_kinesin.py 
        [full path to]/coiled_coil.pdb [full output path to]/bound_kinesin.cif
(coiled coil should be generated with 168 residues)
"""

import sys
import os
import numpy as np
from chimerax.core.commands import run, AtomSpecArg
from chimerax.geometry import align_points, find_close_points, rotation, dihedral
from pathlib import Path


MT_PDB = "6DPV"
MT_TUB_B_BOUND_CHAIN = "B"
MT_TUB_A_CHAIN = "A"
MT_TUB_B_RING_NEIGHBOR_CHAIN = "D"
MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN = "H"

BOUND_KIN_PDB = "3J8Y"
BOUND_KIN_TUB_B_CHAIN = "B"
BOUND_KIN_MOTOR_CHAIN = "K"

COMBINED_ID = "7"

FREE_KIN_PDB = "3KIN"
FREE_KIN_ALIGN_CHAIN = "A"
FREE_KIN_DELETE_CHAIN = "C"
FREE_KIN_COIL_CHAIN1 = "B"
FREE_KIN_COIL_CHAIN2 = "D"
NECKLINKER_START_RESIDUE = 325
NECKLINKER_END_RESIDUE = 338

PEPTIDE_BOND_LENGTH = 1.33
CLASH_DISTANCE = 3.0
CLASH_PENALTY = 10.
NECKLINKER_FIT_PASSES = 3
RAMACHANDRAN_GRID = (
    [(phi, psi) for phi in range( -160, -45, 10 ) for psi in range( 100, 181, 10 )]  # beta / PPII
    + [(phi, psi) for phi in range( -90, -45, 10 ) for psi in range( -60, -25, 10 )]  # alpha
)

COILED_COIL_FILE_PATH = Path( sys.argv[1] )
COILED_COIL_CHAIN1 = "A"
COILED_COIL_CHAIN2 = "B"

SAVE_PATH = Path( sys.argv[2] )

log = session.logger.info
run( session, "close session" )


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

def fmt (v):
    return ",".join( f"{x:.6f}" for x in v )

def atoms (spec):
    return AtomSpecArg.parse( spec, session )[0].evaluate( session ).atoms

def calculate_mt_tangent ():
    ref_tub_b = atoms( f"#{microtubule_id}/{MT_TUB_B_BOUND_CHAIN}@CA" ).scene_coords
    neighbor_tub_b = atoms( f"#{microtubule_id}/{MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN}@CA" ).scene_coords
    tangent = neighbor_tub_b.mean( axis=0 ) - ref_tub_b.mean( axis=0 )
    inter_tub_b_dist = np.linalg.norm( tangent )
    return tangent / inter_tub_b_dist, inter_tub_b_dist

def calculate_mt_normal ():
    ref_tub_b = atoms( f"#{microtubule_id}/{MT_TUB_B_BOUND_CHAIN}@CA" ).scene_coords
    neighbor_tub_b = atoms( f"#{microtubule_id}/{MT_TUB_B_RING_NEIGHBOR_CHAIN}@CA" ).scene_coords
    ref_to_neighbor, _ = align_points( ref_tub_b, neighbor_tub_b )
    mt_axis_direction, mt_axis_point, angle_degrees, _ = ref_to_neighbor.axis_center_angle_shift()
    log( f"angle = {(360. / angle_degrees)} =? ~13 deg" )
    ref_tub_b_center = ref_tub_b.mean( axis=0 )
    axis_to_ref_tub_b = ref_tub_b_center - mt_axis_point
    normal = axis_to_ref_tub_b - np.matmul( axis_to_ref_tub_b, mt_axis_direction ) * mt_axis_direction
    return normal / np.linalg.norm( normal )

def align_kinesin ():
    run( session, f"matchmaker #{bound_kinesin_id}/{BOUND_KIN_TUB_B_CHAIN} to #{microtubule_id}/{MT_TUB_B_BOUND_CHAIN} pairing ss")
    run( session, f"matchmaker #{free_kinesin_id}/{FREE_KIN_ALIGN_CHAIN} to #{bound_kinesin_id}/{BOUND_KIN_MOTOR_CHAIN} pairing ss")

def align_coiled_coil ():
    start = NECKLINKER_END_RESIDUE + 1
    end = NECKLINKER_END_RESIDUE + 14
    *_, coil_transform = run( 
        session, f"align #{coiled_coil_id}/{COILED_COIL_CHAIN1}:1-14@CA "
        f"#{coiled_coil_id}/{COILED_COIL_CHAIN2}:1-14@CA toAtoms #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN2}:{start}-{end}@CA "
        f"#{free_kinesin_id}/{FREE_KIN_COIL_CHAIN1}:{start}-{end}@CA"
    )
    return coil_transform.z_axis()

def prune_kinesin ():
    run( session, f"delete #{bound_kinesin_id}" )
    run( session, f"delete #{free_kinesin_id}/{FREE_KIN_DELETE_CHAIN}" )
    run( session, f"delete #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN2}" )
    run( session, f"delete #{free_kinesin_id}/{FREE_KIN_COIL_CHAIN1} & ::number>{NECKLINKER_END_RESIDUE + 1}" )

def copy_and_rotate_kinesin_motor ():
    motor_copy = run( session, f"combine #{free_kinesin_id} name {FREE_KIN_PDB}_copy" )
    copy_id = motor_copy.id_string
    run( session, f"turn {fmt(coiled_coil_axis)} 180 models #{copy_id} center #{coiled_coil_id} coordinateSystem #{microtubule_id}" )
    return copy_id

def copy_and_extend_coiled_coil ():
    coiled_coil_extend = run( session, f"combine #{coiled_coil_id} name coiled_coil.pdb_extend" )
    extend_id = coiled_coil_extend.id_string
    run( session, f"turn {fmt(coiled_coil_axis)} 120 models #{extend_id} center #{extend_id} coordinateSystem #{microtubule_id}" )
    run( session, f"move {fmt(tangent)} 10 models #{extend_id} coordinateSystem #{microtubule_id}" )
    return extend_id

def copy_and_extend_motor ():
    motor_extend_copy = run( session, f"combine #{free_kinesin_id} name {FREE_KIN_PDB}_copy_extend" )
    motor_extend_copy_id = motor_extend_copy.id_string
    run( session, f"move {fmt(tangent)} 81 models #{motor_extend_copy_id} coordinateSystem #{microtubule_id}" )
    run( session, f"move {fmt(normal)} 15 models #{motor_extend_copy_id} coordinateSystem #{microtubule_id}" )
    return motor_extend_copy_id

def atom_index (numbers, names, number, name):
    return np.where( (numbers == number) & (names == name) )[0][0]

def necklinker_score (coords, clash_mask, end_c, target, fixed):
    distance = np.linalg.norm( coords[end_c] - target )
    clashes = len( find_close_points( coords[clash_mask], fixed, CLASH_DISTANCE )[0] )
    return abs( distance - PEPTIDE_BOND_LENGTH ) + CLASH_PENALTY * clashes

def extend_necklinker ():
    chain = f"#{motor_extend_copy_id}/{FREE_KIN_COIL_CHAIN1}"
    linker = atoms( f"{chain}:{NECKLINKER_START_RESIDUE}-{NECKLINKER_END_RESIDUE + 1}" )
    coords = linker.scene_coords
    numbers = linker.residues.numbers
    names = linker.names
    residue_names = linker.residues.names
    first_prev_c = atoms( f"{chain}:{NECKLINKER_START_RESIDUE - 1}@C" ).scene_coords[0]
    target = atoms( f"#{coiled_coil_extend_id}/{COILED_COIL_CHAIN1}:1@N" ).scene_coords[0]
    fixed = atoms( f"#{microtubule_id},{motor_extend_copy_id},{coiled_coil_extend_id}"
        + f" & ~{chain}:{NECKLINKER_START_RESIDUE - 1}-{NECKLINKER_END_RESIDUE + 1}"
        + f" & ~#{coiled_coil_extend_id}/{COILED_COIL_CHAIN1}:1"
    ).scene_coords
    fixed = fixed[find_close_points( fixed, np.vstack( (coords, target) ), 50. )[0]]
    clash_mask = numbers <= NECKLINKER_END_RESIDUE
    end_c = atom_index( numbers, names, NECKLINKER_END_RESIDUE, "C" )
    for _ in range( NECKLINKER_FIT_PASSES ):
        for number in range( NECKLINKER_START_RESIDUE, NECKLINKER_END_RESIDUE + 1 ):
            n = atom_index( numbers, names, number, "N" )
            ca = atom_index( numbers, names, number, "CA" )
            c = atom_index( numbers, names, number, "C" )
            next_n = atom_index( numbers, names, number + 1, "N" )
            prev_c = first_prev_c if number == NECKLINKER_START_RESIDUE else coords[atom_index( numbers, names, number - 1, "C" )]
            phi_mask = (numbers > number) | ((numbers == number) & ~np.isin( names, ("N", "CA", "H") ))
            psi_mask = (numbers > number) | ((numbers == number) & (names == "O"))
            best_coords = coords
            best_score = necklinker_score( coords, clash_mask, end_c, target, fixed )
            for phi, psi in RAMACHANDRAN_GRID:
                trial = coords.copy()
                if residue_names[n] != "PRO":
                    angle = phi - dihedral( prev_c, trial[n], trial[ca], trial[c] )
                    trial[phi_mask] = rotation( trial[ca] - trial[n], angle, trial[n] ).transform_points( trial[phi_mask] )
                angle = psi - dihedral( trial[n], trial[ca], trial[c], trial[next_n] )
                trial[psi_mask] = rotation( trial[c] - trial[ca], angle, trial[ca] ).transform_points( trial[psi_mask] )
                score = necklinker_score( trial, clash_mask, end_c, target, fixed )
                if score < best_score:
                    best_coords = trial
                    best_score = score
            coords = best_coords
    linker.scene_coords = coords
    log( f"necklinker C-N gap = {np.linalg.norm( coords[end_c] - target ):.2f}, score = {best_score:.2f}" )

def calculate_transform (from_id, to_id, chain1, chain2, chain2MaxResidue):
    residues = f":1-{chain2MaxResidue}" if (chain2MaxResidue > 0) else ""
    from_position = atoms( f"#{from_id}/{chain1},{chain2}{residues}" ).unique_structures[0].scene_position
    to_position = atoms( f"#{to_id}/{chain1},{chain2}{residues}" ).unique_structures[0].scene_position
    transform = to_position * from_position.inverse()
    axis, angle = transform.rotation_axis_and_angle()
    return f"translation = ({fmt( transform.translation() )}), rotation axis = ({fmt( axis )}), angle = {angle:.6f}"

def prune_and_combine ():
    keep_mt = f"{MT_TUB_A_CHAIN},{MT_TUB_B_BOUND_CHAIN},{MT_TUB_B_RING_NEIGHBOR_CHAIN},{MT_TUB_B_FILAMENT_NEIGHBOR_CHAIN}"
    run( session, f"delete #{microtubule_id} & ~#{microtubule_id}/{keep_mt}" )
    combine = f"#{microtubule_id},{free_kinesin_id},{motor_copy_id},{coiled_coil_id},{coiled_coil_extend_id},{motor_extend_copy_id}"
    run( session, f"combine {combine} modelId {COMBINED_ID} name bound_kinesin" )
    run( session, f"delete #{free_kinesin_id}" )
    run( session, f"delete #{motor_copy_id}" )
    run( session, f"delete #{motor_extend_copy_id}" )
    run( session, f"delete #{coiled_coil_id}" )
    run( session, f"delete #{coiled_coil_extend_id}" )
    run( session, f"delete #{microtubule_id}" )


microtubule_id, bound_kinesin_id, free_kinesin_id, coiled_coil_id = load_models()
tangent, inter_tub_b_dist = calculate_mt_tangent()
normal = calculate_mt_normal()
align_kinesin()
coiled_coil_axis = align_coiled_coil()
prune_kinesin()
motor_copy_id = copy_and_rotate_kinesin_motor()
coiled_coil_extend_id = copy_and_extend_coiled_coil()
motor_extend_copy_id = copy_and_extend_motor()
extend_necklinker()
motor_copy_transform = calculate_transform( 
    free_kinesin_id, motor_copy_id, FREE_KIN_ALIGN_CHAIN, FREE_KIN_COIL_CHAIN1, NECKLINKER_START_RESIDUE - 1 
)
motor_extend_transform = calculate_transform( 
    free_kinesin_id, motor_extend_copy_id, FREE_KIN_ALIGN_CHAIN, FREE_KIN_COIL_CHAIN1, NECKLINKER_START_RESIDUE - 1 
)
coiled_coil_extend_transform = calculate_transform( 
    coiled_coil_id, coiled_coil_extend_id, COILED_COIL_CHAIN1, COILED_COIL_CHAIN2, -1 
)
prune_and_combine()

run( session, f"save {SAVE_PATH} models #{COMBINED_ID}" )

log( f"Saved to {SAVE_PATH}" )
log( f"tangent = ({fmt( tangent )})" )
log( f"normal  = ({fmt( normal )})" )
log( f"coiled coil axis direction = ({fmt( coiled_coil_axis )})" )
log( f"filament distance tubB to tubB = {inter_tub_b_dist}" )
log( f"free kinesin -> motor copy: {motor_copy_transform}" )
log( f"free kinesin -> motor extend copy: {motor_extend_transform}" )
log( f"coiled coil -> coiled coil extend: {coiled_coil_extend_transform}" )
