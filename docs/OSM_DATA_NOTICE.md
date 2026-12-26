# OpenStreetMap data

Some SUMO network and route files in this repository are derived from OpenStreetMap data.

**Attribution:** © OpenStreetMap contributors.

**Licence:** [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See also the [OpenStreetMap copyright page](https://www.openstreetmap.org/copyright).

## Files

Training and validation networks, with the matching route files in `demand/`:

- `net/train_osm_ahmedabad_cg_road.net.xml`
- `net/train_osm_kolkata_park_street.net.xml`
- `net/train_osm_mumbai_fort.net.xml`
- `net/train_osm_pune_camp.net.xml` (validation)

Evaluation networks, with the matching route files in `demand/`:

- `net/bengaluru_mg_road.net.xml`
- `net/chennai_omr.net.xml`
- `net/delhi_cp.net.xml`
- `net/hyderabad_abids.net.xml`

The repository does not record the extract dates or queries. The header of each network file shows how it was built with SUMO.

The AGPL licence of the source code does not replace the ODbL terms for this data.
