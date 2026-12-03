class RegentCompany extends AIController {}

function RegentCompany::BuildStop() {
    local towns = AITownList();
    towns.Valuate(AITown.GetPopulation);
    towns.Sort(AIList.SORT_BY_VALUE, false);
    foreach (town, population in towns) {
        local centre = AITown.GetLocation(town);
        local cx = AIMap.GetTileX(centre), cy = AIMap.GetTileY(centre);
        for (local radius = 1; radius <= 12; radius++) {
            for (local dy = -radius; dy <= radius; dy++) {
                for (local dx = -radius; dx <= radius; dx++) {
                    if (abs(dx) != radius && abs(dy) != radius) continue;
                    local x = cx + dx, y = cy + dy;
                    if (x < 1 || y < 1 || x >= AIMap.GetMapSizeX()-1 || y >= AIMap.GetMapSizeY()-1) continue;
                    local tile = AIMap.GetTileIndex(x, y);
                    if (!AITile.IsBuildable(tile) || AIRoad.IsRoadStationTile(tile)) continue;
                    local stride = AIMap.GetMapSizeX();
                    foreach (offset in [-1, 1, -stride, stride]) {
                        local road = tile + offset;
                        if (!AIRoad.IsRoadTile(road)) continue;
                        if (!AIRoad.BuildRoadStation(tile, road, AIRoad.ROADVEHTYPE_BUS, AIStation.STATION_NEW)) continue;

                        local id = AIStation.GetStationID(tile);
                        local company = AICompany.ResolveCompanyID(AICompany.COMPANY_SELF);
                        if (!AIStation.IsValidStation(id) || !AIStation.HasStationType(id, AIStation.STATION_BUS_STOP)
                                || AITile.GetOwner(tile) != company || !AIRoad.IsRoadStationTile(tile)) {
                            AILog.Error("REGENT_FAILED: built a stop but could not verify its type and owner.");
                            return;
                        }
                        AIStation.SetName(id, "Regent Bus Stop");
                        AILog.Info("REGENT_VERIFIED company=" + company + " station=" + id + " tile=" + tile
                            + " x=" + x + " y=" + y + " town=" + AITown.GetName(town));
                        return;
                    }
                }
            }
        }
    }
    AILog.Error("REGENT_FAILED: no suitable bus stop site found.");
}

function RegentCompany::Start() {
    AICompany.SetName("Regent Transit");
    // A loaded company that already owns a bus stop has finished this one-shot task.
    if (AIStationList(AIStation.STATION_BUS_STOP).IsEmpty()) {
        AIRoad.SetCurrentRoadType(AIRoad.ROADTYPE_ROAD);
        AILog.Info("REGENT_STARTED: looking for an empty site beside a town road.");
        this.BuildStop();
    }
    while (true) this.Sleep(1000);
}
