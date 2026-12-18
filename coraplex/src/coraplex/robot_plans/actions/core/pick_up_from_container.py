from dataclasses import dataclass

from coraplex.robot_plans.actions.base import SequentialAction

from cramph.node import StatechartNode

from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule


@dataclass(eq=False, repr=False, kw_only=True)
class PickUpFromContainer(SequentialAction):
    """"
        Base Class for Pick Up Actions regarding objects inside of Containers.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        return []

    # Angle of the container?; Angle of the approach?
    def create_steps(self) -> list[StatechartNode]:
        pass

