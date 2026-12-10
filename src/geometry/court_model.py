from dataclasses import dataclass


@dataclass(frozen=True)
class CourtDimensions:
    length_m: float = 13.4
    doubles_width_m: float = 6.1
    singles_width_m: float = 5.18
    short_service_line_from_net_m: float = 1.98
    back_alley_depth_m: float = 0.76
    net_height_center_m: float = 1.524

    @property
    def net_x_m(self) -> float:
        return self.length_m / 2.0

    @property
    def singles_y_min_m(self) -> float:
        return (self.doubles_width_m - self.singles_width_m) / 2.0

    @property
    def singles_y_max_m(self) -> float:
        return self.doubles_width_m - self.singles_y_min_m

    def active_width_m(self, mode: str) -> float:
        normalized = mode.strip().upper()
        if normalized == "SINGLES":
            return self.singles_width_m
        if normalized == "DOUBLES":
            return self.doubles_width_m
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'SINGLES' or 'DOUBLES'.")

    def expected_player_count(self, mode: str) -> int:
        normalized = mode.strip().upper()
        if normalized == "SINGLES":
            return 2
        if normalized == "DOUBLES":
            return 4
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'SINGLES' or 'DOUBLES'.")