#===========================================
# AE352 FINAL PROJECT
#===========================================

#IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import pandas as pd

#===============================
#CONSTANTS======================
#===============================

m = 2 #kg, Mass
g = 9.81 #m/s^2

#===============================
#EULER ANGLE ROTATION MATRICES==
#===============================
phi, theta, psi = sp.symbols('phi theta psi')
def roll(phi):
    Rx = sp.Matrix([[1, 0, 0],
               [0, sp.cos(phi), -1 * sp.sin(phi)],
               [0, sp.sin(phi), sp.cos(phi)]])
    return Rx

def pitch(theta):
    Ry = sp.Matrix([[sp.cos(theta), 0, sp.sin(theta)],
               [0, 1, 0],
               [-1 * sp.sin(theta), 0, sp.cos(theta)]])
    return Ry


def yaw(psi):
    Rz = sp.Matrix([[sp.cos(psi), -1 * sp.sin(psi), 0],
               [sp.sin(psi), sp.cos(psi), 0],
               [0, 0, 1]])
    return Rz

def Rtot(phi, theta, psi):
    Rtot = yaw(psi) @ roll(phi) @ pitch(theta)
    return Rtot
 
R = Rtot(phi, theta, psi)
print(R)

#=======================================
#TRANSLATIONAL DYNAMICS=================
#=======================================

x, y, z = sp.symbols('x, y, z')
position = sp.Matrix([x, y, z])
thrust = sp.Symbol('thrust')

xdot, ydot, zdot = sp.symbols('xdot ydot zdot')
velocity_inertial = sp.Matrix([xdot, ydot, zdot])

Cd = 1
rho = 1.225 #kg/m^3, normal temperature and pressure
Ax, Ay, Az = 1, 1, 1

def drag(R, velocity_inertial):
    velocity_body = R.T @ velocity_inertial
    u, v, w = velocity_body
    F_drag_body = -1 * (1 / 2) * Cd * rho * sp.Matrix([[Ax * sp.Abs(u) * u],
                                                 [Ay * sp.Abs(v) * v],
                                                  [Az * sp.Abs(w) * w]])
    F_drag_inertial = R @ F_drag_body

    return F_drag_inertial
    

def trans_dynam(R, thrust, velocity_inertial):
    F_gravity = m * sp.Matrix([0, 0, -g])
    F_thrust_body = thrust * sp.Matrix([0, 0, 1])
    F_thrust_inertial = R * F_thrust_body
    F_drag = drag(R, velocity_inertial)
    
    acceleration = (F_gravity + F_thrust_inertial + F_drag) / m
    return acceleration #translational equations of motion

acceleration = trans_dynam(R, thrust, velocity_inertial)

#=======================================
#ROTATIONAL DYNAMICS=================
#=======================================

Ix, Iy, Iz = sp.symbols('Ix Iy Iz', positive=True) 
I = sp.diag(Ix, Iy, Iz) #MOI Matrix, needs to be defined

p, q, r = sp.symbols('p q r') 
omega = sp.Matrix([p, q, r]) #Body angular velocities vector

tau_x, tau_y, tau_z = sp.symbols('tau_x tau_y tau_z')
torque = sp.Matrix([tau_x, tau_y, tau_z]) #Torques vector, needs to be defined


def rot_dynam(torque, omega):
    angular_momentum = I @ omega #Torque vector = MOI matrix * angular acceleration + omega cross angular momentum

    angular_acceleration = I.LUsolve(
        torque - omega.cross(angular_momentum)
    )

    return angular_acceleration

angular_acceleration = rot_dynam(torque, omega)

A = sp.Matrix([
    [1, 0, -sp.sin(theta)],
    [0, sp.cos(phi), sp.sin(phi)*sp.cos(theta)],
    [0, -sp.sin(phi), sp.cos(phi)*sp.cos(theta)]
])

euler_rates = A.LUsolve(omega)

#=======================================
#STATE VECTORS=========================
#=======================================

X = sp.Matrix([x, y, z,
               phi, theta, psi,
               xdot, ydot, zdot,
               p, q, r,])
Xdot = sp.Matrix.vstack(
    velocity_inertial,
    euler_rates,
    acceleration,
    angular_acceleration
)

#=======================================
#NUMERICAL METHOD=========================
#=======================================