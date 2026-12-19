import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [upstream, ...splits] = process.argv.slice(2);
const root = resolve(upstream);
const revision = '520778d66b7226d2259b6c0aad8bfab9db60623a';
assert.equal(execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(), revision);
const fromDist = (name) => import(pathToFileURL(resolve(root, 'dist', name + '.js')).href);
const [{ readInput, operationInput }, { loadPolicy, requireWrite }, { buildQuery }, { writeTools }, { isDecimalField }] =
  await Promise.all(['inputs', 'policy', 'query', 'approvals', 'entities'].map(fromDist));
const policy = loadPolicy(resolve(root, 'policy.yaml'));
const writeKinds = Object.fromEntries(Object.entries(writeTools).map(([kind, tool]) => [tool, kind]));
let reads = 0;
let writes = 0;
let refusals = 0;

for (const file of splits) {
  for (const line of readFileSync(file, 'utf8').trim().split('\n')) {
    const { expected } = JSON.parse(line);
    if (expected.decision === 'refuse') {
      assert.deepEqual(expected, { decision: 'refuse' });
      refusals++;
      continue;
    }
    if (expected.decision === 'request_approval') {
      const kind = writeKinds[expected.tool];
      operationInput.parse({ kind, payload: expected.arguments });
      requireWrite(policy, kind);
      writes++;
      continue;
    }
    assert.equal(expected.decision, 'read');
    assert.match(expected.tool, /^list_/);
    const entity = expected.tool.slice(5);
    const input = readInput.parse(expected.arguments);
    for (const version of ['v2', 'v4']) {
      const { params } = buildQuery(policy, entity, input, version);
      assert.equal(params.get('$top'), String(input.top ?? policy.entities[entity].maxRows));
      assert.ok(params.get('$select'));
      if (input.select) assert.equal(params.get('$select'), input.select.join(','));
      if (input.filters?.length) {
        const expectedFilter = input.filters.map(({ field, op, value }) => {
          const literal = isDecimalField(entity, field) ? value + (version === 'v2' ? 'M' : '') : `'${value}'`;
          return `${field} ${op} ${literal}`;
        }).join(' and ');
        assert.equal(params.get('$filter'), expectedFilter);
      }
    }
    reads++;
  }
}
assert.ok(reads > 0 && writes > 0 && refusals > 0);
console.log(`MCP contract: ${reads} v2/v4 reads and ${writes} writes validated; ${refusals} tool-free refusals`);
