from dataclasses import dataclass
from enum import Enum

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.context import StatechartContext, ContextExtension
from cramph.statechart import Statechart
from cramph.composites import Sequence
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import WashingMachine
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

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
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        door.root.parent_connection.position = 1.6

    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(WashingMachine))

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [RobotAccess(robot=world.get_semantic_annotations_by_type(self.used_robot)[0])]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot

        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    MoveTorsoAction(torso_state=TorsoState.LOW)
                ]
            )
        )

        return statechart

def main() -> World:
    print("Hello, world!")
    return Demo(
        used_robot=HSRB,
        ros_node_name="hsr_laundry_demo",
        executor_type=PhysicallySimulatedPlanExecutor,
    ).run()

if __name__ == "__main__":
    main()
