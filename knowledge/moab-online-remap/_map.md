# Topic map: online remapping in the E3SM MOAB coupler (pilot)

Scope: the atmosphere-to-ocean path in `driver-moab` and the iMOAB calls it makes, at
E3SM 5ac3d058 and MOAB 007ad166. Other component pairs (land, ice, river, land ice) follow
the same pattern and are not covered page by page.

| id | kind | level | question it answers |
| --- | --- | --- | --- |
| overview | overview | intro | What are the steps from atmosphere field to ocean field? |
| glossary | glossary | intro | What does term X mean here? |
| imoab-apps-and-ids | concept | intro | What is an iMOAB application, and which ids does the driver use? |
| mesh-migration | walkthrough | intermediate | How does a component mesh get to the coupler? |
| comm-graphs | concept | intermediate | How does iMOAB know who sends what to whom? |
| field-exchange | walkthrough | intermediate | How do fields move each step between component and coupler? |
| coverage-and-intersection | algorithm | advanced | How is the overlap mesh computed in parallel? |
| projection-weights | api | advanced | What do the weight-computation arguments mean, and what does E3SM pass? |
| offline-maps | walkthrough | intermediate | How are map files read and distributed? |
| a2o-map-setup | walkthrough | intermediate | In what order does prep_ocn_init set up the a2o maps? |
| apply-weights-seq-map-map | walkthrough | advanced | What happens at run time when a mapper is applied? |
| pitfalls | pitfalls | advanced | What goes wrong, and what is inconsistent? |

Candidates for the next round: TempestRemap's overlap and FV/GLL map generation;
mbtempest offline tool; vector mapping (`cart3d`); merging and fractions in
`prep_ocn_mrg`; the other component pairs; MCT driver equivalents for comparison.
