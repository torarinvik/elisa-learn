"""The Python binding of the policies against their C header. Run it with `make test-library`."""

import re
import unittest
from pathlib import Path

from elisa_learn._reward._actor_batch import SIGNATURES, Rule

HEADER = Path(__file__).resolve().parents[2] / "build" / "elisa_learn_policies.h"
KINDS = {
    "uint32_t": "c_uint", "uint32_t *": "LP_c_uint", "const uint32_t *": "LP_c_uint", "uint64_t": "c_ulong",
    "uint64_t *": "LP_c_ulong", "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "float *": "LP_c_float",
    "const float *": "LP_c_float", "double *": "LP_c_double", "const double *": "LP_c_double",
    "const char *": "c_char_p", "ElisaLearnPolicyRule *": "LP_Rule",
}


@unittest.skipUnless(HEADER.is_file(), "run make library")
class PolicyBindingTest(unittest.TestCase):
    def test_binding_declares_what_the_header_does(self) -> None:
        header = HEADER.read_text()
        found = {}
        for name, parameters in re.findall(r"^int32_t elisa_learn_policy_(\w+)\((.*)\);$", header, re.MULTILINE):
            found[name] = [KINDS[re.sub(r"arg\d+(_len)?$", "", part).strip()] for part in parameters.split(", ")]
        self.assertEqual(found, {name: [kind.__name__ for kind in kinds] for name, kinds in SIGNATURES.items()})
        rule = re.search(r"struct ElisaLearnPolicyRule \{(.*?)\}", header, re.DOTALL)
        self.assertIsNotNone(rule)
        self.assertEqual(re.findall(r"double (\w+);", rule.group(1)), [name for name, _ in Rule._fields_])


if __name__ == "__main__":
    unittest.main()
