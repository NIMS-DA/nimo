# Instrument integration examples

NIMO 3 keeps `STAN` as the built-in example for exchanging files with an instrument.
The seven files below show how earlier projects adapted the workflow to specific
equipment. They are available in the GitHub repository and are excluded from the
Python distribution.

| Instrument | Prepare input | Read results |
| --- | --- | --- |
| NAREE | [preparation_input_naree.py](NAREE/preparation_input_naree.py) | [analysis_output_naree.py](NAREE/analysis_output_naree.py) |
| COMBAT | [preparation_input_combat.py](COMBAT/preparation_input_combat.py) | [analysis_output_combat.py](COMBAT/analysis_output_combat.py) |
| CERTUS | [preparation_input_certus.py](CERTUS/preparation_input_certus.py) | — |
| CERTUS_SC | [preparation_input_certus_sc.py](CERTUS_SC/preparation_input_certus_sc.py) | — |
| SD8 | — | [analysis_output_sd8.py](SD8/analysis_output_sd8.py) |

## Migrating a workflow from NIMO 2

Calls to `nimo.preparation_input` and `nimo.analysis_output` with these
instrument names now raise `ValueError`. Copy the relevant files into your own
instrument application and adapt their file paths, formats, channel mappings,
and start and completion signals to your setup. The CERTUS examples read a
local `CERTUS_Mapping_Table.csv`. The SD8 example uses pandas.

Some examples send start signals and write to fixed filenames. Test with
copies of the data in a separate directory disconnected from the instrument
before using them in an experiment.

For a new workflow, see the [STAN input](../../nimo/input_tools/preparation_input_standard.py)
and [STAN output](../../nimo/output_tools/analysis_output_standard.py) examples.
Use `nimo.output_update` to register results in proposal order, or
`nimo.insert_objectives` to match measurements by descriptor values.
Register each result only once.
