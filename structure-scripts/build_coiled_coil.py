"""
Build ideal parallel two-stranded poly-Ala coiled coil

Run in Terminal:
    python build_coiled_coil.py n_residues output_path
"""

import argparse
import sys
import numpy as np
from pathlib import Path

SUPERCOIL_RADIUS = 4.9  # Å
SUPERCOIL_PITCH = 150.0  # Å
RESIDUES_PER_SUPERCOIL_TURN = 3.5
SUPERCOIL_RISE_PER_RADIAN = SUPERCOIL_PITCH / (2 * np.pi)
SUPERCOIL_ARC_PER_RADIAN = np.hypot(SUPERCOIL_RADIUS, SUPERCOIL_RISE_PER_RADIAN)
SUPERCOIL_TORSION = SUPERCOIL_RISE_PER_RADIAN / (SUPERCOIL_RADIUS ** 2 + SUPERCOIL_RISE_PER_RADIAN ** 2)
TARGET_PHASE_PER_RESIDUE = 2 * np.pi / RESIDUES_PER_SUPERCOIL_TURN
ALPHA_HELIX_CA_RADIUS = 2.26  # Å
TEST_HELIX_RESIDUES = 40
ALPHA_HELIX_PSI = -47.0  # °
ALPHA_HELIX_PHI_SEARCH_RANGE = (-75.0, -50.0)  # °
OCCUPANCY = 1.00
B_FACTOR = 0.00

# Engh & Huber 1991
BOND_LENGTH_N_CA = 1.458  # Å
BOND_LENGTH_CA_C = 1.525  # Å
BOND_LENGTH_C_N = 1.329  # Å
BOND_LENGTH_C_O = 1.231  # Å
ANGLE_C_N_CA = 121.7  # °
ANGLE_N_CA_C = 111.2  # °
ANGLE_CA_C_N = 116.2  # °
ANGLE_CA_C_O = 120.5  # °
BOND_LENGTH_CA_CB = 1.530  # Å
ANGLE_N_CA_CB = 110.5  # °
ANGLE_C_CA_CB = 110.1  # °


def place (a, b, c, bond, angle, torsion):
    """Position of atom d given a, b, c, bond length c-d, angle b-c-d, torsion a-b-c-d."""
    angle, torsion = np.radians( angle ), np.radians( torsion )
    bc = (c - b) / np.linalg.norm( c - b )
    n = np.cross( b - a, bc )
    n /= np.linalg.norm( n )
    m = np.cross( n, bc )
    return c + bond * (-np.cos( angle ) * bc + np.sin( angle ) * np.cos( torsion ) * m + np.sin( angle ) * np.sin( torsion ) * n)


def place_carbon_beta (n, ca, c):
    to_n = (n - ca) / np.linalg.norm( n - ca )
    to_c = (c - ca) / np.linalg.norm( c - ca )
    out_of_plane = np.cross( to_n, to_c )
    out_of_plane /= np.linalg.norm( out_of_plane )
    cos_n, cos_c = np.cos( np.radians( ANGLE_N_CA_CB ) ), np.cos( np.radians( ANGLE_C_CA_CB ) )
    g = np.dot( to_n, to_c )
    x = (cos_n - g * cos_c) / (1 - g ** 2)
    y = (cos_c - g * cos_n) / (1 - g ** 2)
    in_plane = x * to_n + y * to_c
    z = np.sqrt( 1 - np.dot( in_plane, in_plane ) )
    return ca + BOND_LENGTH_CA_CB * (in_plane + z * out_of_plane)


def build_straight_helix (n_res, phi, psi):
    """Backbone N, CA, C, O and CB of an ideal straight helix."""
    n_ca_c = np.radians(ANGLE_N_CA_C)
    N = [np.zeros( 3 )]
    CA = [np.array( [BOND_LENGTH_N_CA, 0, 0] )]
    C = [CA[0] + BOND_LENGTH_CA_C * np.array( [-np.cos(n_ca_c), np.sin(n_ca_c), 0] )]
    for _ in range( n_res ):
        N.append( place( N[-1], CA[-1], C[-1], BOND_LENGTH_C_N, ANGLE_CA_C_N, psi ) )
        CA.append( place( CA[-1], C[-1], N[-1], BOND_LENGTH_N_CA, ANGLE_C_N_CA, 180 ) )
        C.append( place( C[-1], N[-1], CA[-1], BOND_LENGTH_CA_C, ANGLE_N_CA_C, phi ) )
    O = [ place( N[i], CA[i], C[i], BOND_LENGTH_C_O, ANGLE_CA_C_O, psi + 180 ) for i in range( n_res )]
    CB = [place_carbon_beta( N[i], CA[i], C[i] ) for i in range( n_res )]
    return N[:n_res], CA[:n_res], C[:n_res], O, CB


def helix_frame (ca):
    """Helix axis from CA atoms; returns a function giving cylindrical coords (radius, phase, height)."""
    ca = np.array( ca )
    axis_points = []
    for i in range(1, len( ca ) - 1):
        bisector = (ca[i - 1] - ca[i]) + (ca[i + 1] - ca[i])
        axis_points.append( ca[i] + ALPHA_HELIX_CA_RADIUS * bisector / np.linalg.norm( bisector ) )
    axis_points = np.array( axis_points )
    center = axis_points.mean( 0 )
    axis = np.linalg.svd( axis_points - center )[2][0]
    axis *= np.sign( np.dot( ca[-1] - ca[0], axis ) )
    e1 = ca[0] - center - np.dot( ca[0] - center, axis ) * axis
    e1 /= np.linalg.norm( e1 )
    e2 = np.cross( axis, e1 )

    def cylindrical (p):
        d = p - center
        return np.hypot( np.dot( d, e1 ), np.dot( d, e2 ) ), np.arctan2( np.dot( d, e2 ), np.dot( d, e1 ) ), np.dot( d, axis )

    return cylindrical


def twist_and_rise (ca, cylindrical):
    """Mean phase advance (radians) and rise (Å) per residue of a straight helix."""
    cyl = [cylindrical( p ) for p in ca]
    twist = np.mean( [(cyl[i + 1][1] - cyl[i][1]) % (2 * np.pi) for i in range( len( cyl ) - 1 )] )
    rise = np.mean( [cyl[i + 1][2] - cyl[i][2] for i in range( len( cyl ) - 1 )] )
    return twist, rise


def phase_per_residue (phi):
    """Helix phase advance per residue measured relative to the supercoil normal."""
    _, ca, _, _, _ = build_straight_helix( TEST_HELIX_RESIDUES, phi, ALPHA_HELIX_PSI )
    twist, rise = twist_and_rise( ca, helix_frame( ca ) )
    return twist + SUPERCOIL_TORSION * rise


def solve_phi ():
    """Bisection for the phi that gives TARGET_PHASE_PER_RESIDUE."""
    low, high = ALPHA_HELIX_PHI_SEARCH_RANGE
    f_low = phase_per_residue( low ) - TARGET_PHASE_PER_RESIDUE
    if f_low * (phase_per_residue( high ) - TARGET_PHASE_PER_RESIDUE) > 0:
        raise ValueError( f"No phi in {ALPHA_HELIX_PHI_SEARCH_RANGE} gives the target residues per turn" )
    for _ in range( 60 ):
        mid = (low + high) / 2
        f_mid = phase_per_residue( mid ) - TARGET_PHASE_PER_RESIDUE
        if f_mid * f_low > 0:
            low, f_low = mid, f_mid
        else:
            high = mid
    return (low + high) / 2


def supercoil_frame(s):
    """Point, inward normal and binormal on the left-handed supercoil at arc length s."""
    t = -s / SUPERCOIL_ARC_PER_RADIAN
    point = np.array( [SUPERCOIL_RADIUS * np.cos( t ), SUPERCOIL_RADIUS * np.sin( t ), -SUPERCOIL_RISE_PER_RADIAN * t] )
    tangent = np.array( [SUPERCOIL_RADIUS * np.sin( t ), -SUPERCOIL_RADIUS * np.cos( t ),
                        SUPERCOIL_RISE_PER_RADIAN] ) / SUPERCOIL_ARC_PER_RADIAN
    inward = -np.array( [np.cos( t ), np.sin( t ), 0.0] )
    return point, inward, np.cross( tangent, inward )


def parse_args ():
    parser = argparse.ArgumentParser( description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter )
    parser.add_argument( "n_residues", type=int )
    parser.add_argument( "--output_path", type=Path, default="coiled_coil.pdb" )
    return parser.parse_args()


def main ():
    args = parse_args()

    phi = solve_phi()
    N, CA, C, O, CB = build_straight_helix( args.n_residues, phi, ALPHA_HELIX_PSI )
    cylindrical = helix_frame( CA )
    ca_cyl = [cylindrical( p ) for p in CA]
    helix_twist, _ = twist_and_rise( CA, cylindrical )
    z_start = ca_cyl[0][2]

    lines, serial = [], 1
    for chain, rotation in (("A", 0.0), ("B", np.pi)):
        rz = np.array( [[np.cos( rotation ), -np.sin( rotation ), 0], [np.sin( rotation ), np.cos( rotation ), 0], [0, 0, 1]])
        for i in range( args.n_residues ):
            for name, xyz in (("N", N[i]), ("CA", CA[i]), ("C", C[i]), ("O", O[i]), ("CB", CB[i])):
                r, phase, z = cylindrical( xyz )
                offset = np.arctan2( np.sin( phase - ca_cyl[i][1] ), np.cos( phase - ca_cyl[i][1] ) )
                s = z - z_start
                point, inward, binormal = supercoil_frame( s )
                angle = i * helix_twist + offset + SUPERCOIL_TORSION * s
                p = np.matmul( rz, point + r * (np.cos( angle ) * inward + np.sin( angle ) * binormal) )
                lines.append( "ATOM  %5d  %-3s ALA %s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %s" % (
                    serial, name, chain, i + 1, *p, OCCUPANCY, B_FACTOR, name[0]
                ) )
                serial += 1

    with open( args.output_path, "w" ) as f:
        f.write( f"REMARK ideal parallel dimeric poly-Ala coiled coil, {args.n_residues} res/chain, "
                f"supercoil radius {SUPERCOIL_RADIUS} Å, pitch {SUPERCOIL_PITCH} Å\n" )
        f.write( "\n".join( lines ) + "\nEND\n" )
    print( f"saved to {args.output_path}" )

if __name__ == "__main__":
    main()
