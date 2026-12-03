from openmm.app import *
from openmm import *
from openmm.unit import *
import gc
import numpy
from dcdsubsetreporter import DCDSubsetReporter

amb = AmberPrmtopFile('input.parm7')
crd = AmberInpcrdFile('input.rst7')
system = amb.createSystem(nonbondedMethod=PME, nonbondedCutoff=1.2*nanometer, switchDistance=1.0*nanometer, ewaldErrorTolerance = 0.0001, constraints=HBonds)

restrini = CustomExternalForce('k*periodicdistance(x, y, z, x0, y0, z0)^2')
rstridini=system.addForce(restrini)
restrini.addGlobalParameter('k', 100.0*kilojoules_per_mole/nanometer)
restrini.addPerParticleParameter('x0')
restrini.addPerParticleParameter('y0')
restrini.addPerParticleParameter('z0')
fixat=["C1'","C2","C2'","C3'","C4","C4'","C5","C7","C5'","C6","C8","N1","N2","N3","N4","N6","N7","N9","OP1","O2","OP2","O3'","O4","O4'","O5'","O6","P"]
for atom in amb.topology.atoms():
    if atom.name in fixat and atom.residue.name != 'MTH':
        restrini.addParticle(atom.index, crd.positions[atom.index])
print('Nrestr=',restrini.getNumParticles())

ions=[]
rest=[]
for atom in amb.topology.atoms():
    if atom.name == 'CS' or atom.name == 'NA' or atom.name == 'LI' or atom.name == 'CL' or atom.name == 'K' or atom.name == 'F':
        ions=numpy.append(ions,atom.index)
    else:
        if system.getParticleMass(atom.index) != 0*amu: rest=numpy.append(rest,atom.index)
print('Nion=',len(ions),'Nrest=',len(rest))
integrator = NoseHooverIntegrator(0.002*picoseconds)
integrator.addSubsystemThermostat(rest, [], 300*kelvin, 1/picosecond, 300*kelvin, 1/picosecond)
integrator.addSubsystemThermostat(ions, [], 500*kelvin, 1/picosecond, 500*kelvin, 1/picosecond)
platform = Platform.getPlatformByName('CUDA')
platform.setPropertyDefaultValue('Precision','mixed')
simulation = Simulation(amb.topology, system, integrator, platform)
simulation.context.setPositions(crd.positions)

simulation.minimizeEnergy(maxIterations=500)

system.addForce(MonteCarloBarostat(1*bar, 300*kelvin))
simulation.context.reinitialize(preserveState=True)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))

simulation.reporters.append(StateDataReporter('log.txt', 5000, step=True, potentialEnergy=True, temperature=True, volume=True, speed=True, separator='	'))
simulation.step(500000)

for i in range(1,21):
    print(i)
    integrator.getThermostat(1).setTemperature((500-10*i)*kelvin)
    integrator.step(25000)

HBrstr = CustomBondForce('4.184*(3.37333*(r*10+0.82886)^2-4*0.0516623654*((0.21595385/r)^12-(0.21595385/r)^6)+33.206371*0.7748*0.352/r)')
HBrstr.setUsesPeriodicBoundaryConditions(True)
rstrid = system.addForce(HBrstr)
HBrstr.addBond(18,2083)
HBrstr.addBond(1035,1063)
system.removeForce(rstridini)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))

del integrator
del simulation
gc.collect()
integrator = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 0.002*picoseconds)
simulation = Simulation(amb.topology, system, integrator, platform)
with open('restart.dat', 'r') as f:simulation.context.setState(openmm.XmlSerializer.deserialize(f.read()))
simulation.context.reinitialize(preserveState=True)
indices_list = []
for atom in simulation.topology.atoms():
    if atom.residue.name != 'HOHa' and atom.residue.name != 'MTHa' and (not atom.name.startswith('D')) and (not atom.name.startswith('LP')) and (not atom.name.startswith('EP')):
        indices_list.append(atom.index)
print(f'Selected {len(indices_list)} / {simulation.topology.getNumAtoms()} atoms')
simulation.reporters.append(DCDSubsetReporter('trj.dcd', 5000, indices_list))
simulation.reporters.append(StateDataReporter('log.txt', 5000, step=True, potentialEnergy=True, temperature=True, volume=True, speed=True, separator='	'))
simulation.step(52500000)

state = simulation.context.getState( getPositions=True, getVelocities=True )
with open('restart.dat', 'w') as f:f.write(openmm.XmlSerializer.serialize(state))
