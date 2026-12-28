<script setup lang="ts">
import { computed } from 'vue';
import { formatFormulaTokens } from '../utils/formatters';

const props = defineProps<{
  formula?: string | null;
}>();

const tokens = computed(() => formatFormulaTokens(props.formula));
</script>

<template>
  <span class="inline-flex items-baseline">
    <template v-for="(tok, idx) in tokens" :key="idx">
      <sub v-if="tok.sub" class="text-[0.75em] leading-none relative top-[0.22em]">{{ tok.text }}</sub>
      <span v-else>{{ tok.text }}</span>
    </template>
  </span>
</template>
