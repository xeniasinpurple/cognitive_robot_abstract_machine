import math
from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction, PathPlanningNavigateAction
from cramph.context import StatechartContext, ContextExtension
from cramph.statechart import Statechart
from cramph.composites import Sequence, Parallel
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from krrood_spatial_math.spatial_types import Pose, Pose2D, HomogeneousTransformationMatrix, RotationMatrix
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionBetweenGroups
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.semantic_annotations.semantic_annotations import WashingMachine, Floor, LaundryBasket, TShirt
from semantic_digital_twin.specifications.connections import Connection6DoFSpecification
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale


class SceneEntity(Enum):
    FLOOR = "floor"
    TABLE = "table"
    T_SHIRT = "t_shirt"
    WASHING_MACHINE = "washing_machine"
    LAUNDRY_BASKET = "laundry_basket"

@dataclass
class Demo(RobotDemonstration):
    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(self.used_robot)

    def populate_scene(self, world: World) -> None:
        # Washing Machine with an open door
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        [drum] = washing_machine.containers
        door.root.parent_connection.position = 1.9#(2*math.pi)/3

        # Empty laundry basket
        with world.modify_world():
            basket = LaundryBasket.create_with_new_body_in_world(
                name=SceneEntity.LAUNDRY_BASKET.value,
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=washing_machine.root.global_pose.x, y=washing_machine.root.global_pose.y)
                                  @ HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=0.6, z=0.01, yaw=math.pi),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(0.35, 0.5, 0.25),
            )

            # Added blocks as T-Shirt Substitute
            tshirt1 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "1",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x + 0.03, y=drum.root.global_pose.y, z=drum.root.global_pose.z),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

            tshirt2 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "2",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x + 0.02, y=drum.root.global_pose.y-0.15, z=drum.root.global_pose.z+0.05),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

            tshirt3 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "3",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x + 0.03, y=drum.root.global_pose.y+0.15, z=drum.root.global_pose.z-0.05),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(WashingMachine)) and bool(world.get_semantic_annotations_by_type(LaundryBasket)) and bool(world.get_semantic_annotations_by_type(TShirt))

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)

        # With this the simulation won't break, due to the Robot being too close to the floor.
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        tshirt.root
                        for tshirt in world.get_semantic_annotations_by_type(TShirt)
                    ],
                )
            )
        return [RobotAccess(robot=robot)]

    def build_simulation(self, world: World) -> MujocoSim:
        return MujocoSim(
            world=world,
            headless=False,
            cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
            noslip_iterations=3,
        )

    def build_statechart(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms

        [washing_machine] = context.world.get_semantic_annotations_by_type(WashingMachine)


        robot_infront_wm = Pose2D.from_xy_yaw(x=washing_machine.root.global_pose.x + 1.5, y=washing_machine.root.global_pose.y + 0, yaw=math.pi, reference_frame=context.world.root)

        # Grasp position needs to be worked on, due to the robot not really fitting into the porthole from the front
        robot_before_grasp = Pose2D.from_xy_yaw(x=washing_machine.root.global_pose.x + 0.8, y=washing_machine.root.global_pose.y + 0, yaw=math.pi, reference_frame=context.world.root)

        tshirt1 = context.world.get_semantic_annotations_by_type(TShirt)[0]
        #gc1 = GraspsByCloseness(graspable=tshirt1, standing_position=robot_infront_wm)()[0]
        gc1 = GraspCandidate(tshirt1, Pose(
                orientation=RotationMatrix.from_rpy(pitch=np.pi / 2).quaternion,
                reference_frame=tshirt1.root,
            ),)



        '''executor = StatechartExecutor(
            context=context,
            extensions=[
                MotionControl(
                    qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
                )
            ],
        )
            node=Sequence(
                nodes=[
                    #GetReadyToDriveAction(),
                    #PathPlanningNavigateAction(planar_goal_pose=robot_infront_wm),

                    #SetGripperAction(gripper_configuration=arm.end_effector.default_configuration(state_type=GripperState.OPEN)),
                    #SetGripperAction(gripper_configuration=arm.end_effector.default_configuration(state_type=GripperState.CLOSE)),
                    #MoveManipulatorAction(arm=arm, goal_pose=gripper_pose_before_grasp, allow_gripper_collision=False)
                ]
            )
                    Parallel(
                        nodes=[
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_FLEX): -math.pi / 2})),
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_ROLL): -math.pi / 2})),
                        ]
                    )'''

        statechart = Statechart(context=context)
        statechart.add_node(node=
            Sequence(
                nodes=[
                    PathPlanningNavigateAction(planar_goal_pose=robot_infront_wm),
                    Parallel(
                        # Lift the torso up and stretch the arm out
                        nodes=[
                            JointPositionList(goal_state=JointState.from_mapping( # Why are Connection and ActiveConnection1DOF different and can be used interchangeably?
                                {context.world.get_connection_by_name(HSRBJoint.TORSO_LIFT): 0.10})),
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.ARM_FLEX): -math.pi / 2})),
                        ]
                    ),
                    Parallel(
                        nodes=[
                            NavigateAction(planar_goal_pose=robot_before_grasp),
                        ]
                    ),
                    Parallel(
                        # Bend the frist downward
                        nodes=[
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_FLEX): -math.pi / 2})),
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_ROLL): -math.pi / 2})),
                        ]
                    )
                ]
            )
        )

        return statechart


def main() -> World:
    return Demo(
        used_robot=HSRB,
        ros_node_name="hsr_laundry_demo",
        executor_type=PhysicallySimulatedPlanExecutor,
        collision_avoidance=True,
    ).run()

if __name__ == "__main__":
    main()