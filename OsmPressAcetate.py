from openmm.app import *
from openmm import *
from openmm.unit import *
import gc
import numpy
from dcdsubsetreporter import DCDSubsetReporter
import time

amb = AmberPrmtopFile('input.parm7')
crd = AmberInpcrdFile('input.rst7')
system = amb.createSystem(nonbondedMethod=PME, nonbondedCutoff=1.2*nanometer, switchDistance=1.0*nanometer, ewaldErrorTolerance = 0.0001, constraints=HBonds)

nbforce = [system.getForce(i) for i in range(system.getNumForces()) if isinstance(system.getForce(i), openmm.NonbondedForce)][0]

lrestrbox = CustomExternalForce('2000*min(0,z-2)^2')
lrstridbox=system.addForce(lrestrbox)
rrestrbox = CustomExternalForce('2000*max(0,z-7)^2')
rrstridbox=system.addForce(rrestrbox)

ionsnam=['LI','ACT']
heavy=['LI','C','CH3','O','OXT']
ions=[]
rest=[]
heavyids=[]
for atom in amb.topology.atoms():
    if atom.residue.name in ionsnam:
        ions=numpy.append(ions,atom.index)
        if atom.name in heavy:
              heavyids.append(atom.index)
              lrestrbox.addParticle(atom.index)
              rrestrbox.addParticle(atom.index)
    else:
        if system.getParticleMass(atom.index) != 0*amu: rest=numpy.append(rest,atom.index)
        if atom.name == 'O':heavyids.append(atom.index)
print('Nion=',len(ions),'Nrest=',len(rest),'Nheavy=',len(heavyids))
integrator = NoseHooverIntegrator(0.002*picoseconds)
integrator.addSubsystemThermostat(rest, [], 298*kelvin, 1/picosecond, 298*kelvin, 1/picosecond)
integrator.addSubsystemThermostat(ions, [], 500*kelvin, 1/picosecond, 500*kelvin, 1/picosecond)
platform = Platform.getPlatformByName('CUDA')
platform.setPropertyDefaultValue('Precision','mixed')
simulation = Simulation(amb.topology, system, integrator, platform)
simulation.context.setPositions(crd.positions)
simulation.minimizeEnergy(maxIterations=500)

system.addForce(MonteCarloAnisotropicBarostat([1*bar,1*bar,1*bar], 298*kelvin, False, False, True))
simulation.context.reinitialize(preserveState=True)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))

simulation.reporters.append(StateDataReporter('log.txt', 5000, step=True, potentialEnergy=True, temperature=True, volume=True, speed=True, separator='	'))
simulation.step(500000)

for i in range(1,21):
    print(i)
    integrator.getThermostat(1).setTemperature((500-10*i)*kelvin)
    integrator.step(25000)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))

del integrator
del simulation
gc.collect()
integrator = LangevinMiddleIntegrator(298*kelvin, 1/picosecond, 0.002*picoseconds)
simulation = Simulation(amb.topology, system, integrator, platform)
with open('restart.dat', 'r') as f:simulation.context.setState(openmm.XmlSerializer.deserialize(f.read()))
simulation.context.reinitialize(preserveState=True)
print(f'Selected {len(heavyids)} / {simulation.topology.getNumAtoms()} atoms')
simulation.reporters.append(DCDSubsetReporter('trj.dcd', 5000, heavyids))
simulation.reporters.append(StateDataReporter('log.txt', 5000, step=True, potentialEnergy=True, temperature=True, volume=True, speed=True, separator='	'))
#simulation.runForClockTime(4.9)
simulation.step(52500000)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))
