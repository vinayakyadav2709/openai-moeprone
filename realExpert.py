import torch
import json
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

class RealExpertMonitor:
    def __init__(self, model_name="openai/gpt-oss-20b"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        self.model.eval()
        
        # Real activation storage
        self.expert_activations = defaultdict(list)
        self.routing_weights = defaultdict(list)
        
    def patch_router_for_logging(self):
        """Patch MoE router to capture REAL activations"""
        
        def create_logging_hook(layer_name):
            def hook_fn(module, input, output):
                # Extract real router logits and decisions
                try:
                    if hasattr(module, 'gate') or 'router' in str(type(module)).lower():
                        if isinstance(output, tuple):
                            router_logits = output[0] if torch.is_tensor(output[0]) else output[1]
                        else:
                            router_logits = output
                        
                        if torch.is_tensor(router_logits):
                            # Convert to float32 to avoid BFloat16 issues
                            logits_float = router_logits.float()
                            
                            # Get top-4 experts (GPT-OSS standard)
                            top_experts = torch.topk(logits_float, k=4, dim=-1)
                            expert_indices = top_experts.indices.cpu().numpy()
                            expert_weights = top_experts.values.cpu().numpy()
                            
                            # Store REAL activations
                            self.expert_activations[layer_name].append(expert_indices)
                            self.routing_weights[layer_name].append(expert_weights)
                            
                except Exception as e:
                    print(f"Hook error in {layer_name}: {e}")
            
            return hook_fn
        
        # Register hooks on actual MoE layers
        hooks = []
        for name, module in self.model.named_modules():
            if any(keyword in name.lower() for keyword in ['router', 'gate', 'moe']):
                hook = module.register_forward_hook(create_logging_hook(name))
                hooks.append(hook)
                print(f"✓ Hooked: {name}")
        
        return hooks
    
    def analyze_real_usage(self, questions):
        """Run ACTUAL inference and capture expert usage"""
        print(f"🔍 Analyzing {len(questions)} questions with REAL inference...")
        
        hooks = self.patch_router_for_logging()
        
        try:
            for i, question in enumerate(questions):
                print(f"Processing {i+1}/{len(questions)}: {question[:50]}...")
                
                # REAL inference through GPT-OSS
                inputs = self.tokenizer(question, return_tensors="pt", max_length=128, truncation=True)
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    # This triggers REAL expert routing
                    _ = self.model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id
                    )
        
        finally:
            # Cleanup hooks
            for hook in hooks:
                hook.remove()
        
        return self._process_real_activations()
    
    def _process_real_activations(self):
        """Process captured REAL activation data"""
        if not self.expert_activations:
            return {"error": "No real activations captured"}
        
        analysis = {}
        for layer_name, activations_list in self.expert_activations.items():
            if not activations_list:
                continue
                
            # Combine all activation data
            all_activations = np.concatenate(activations_list, axis=0)
            expert_usage = defaultdict(int)
            
            # Count real expert usage
            for activation_batch in all_activations:
                for token_experts in activation_batch:
                    for expert_id in token_experts:
                        expert_usage[int(expert_id)] += 1
            
            # Calculate percentages
            total_activations = sum(expert_usage.values())
            expert_percentages = {
                eid: (count / total_activations) * 100 
                for eid, count in expert_usage.items()
            }
            
            # Identify low-usage experts
            sorted_experts = sorted(expert_percentages.items(), key=lambda x: x[1], reverse=True)
            low_usage = [eid for eid, pct in sorted_experts if pct < 5.0]
            
            analysis[layer_name] = {
                'total_activations': total_activations,
                'expert_usage': dict(sorted_experts),
                'top_5': sorted_experts[:5],
                'low_usage_experts': low_usage,
                'pruning_potential': len(low_usage) / len(expert_usage) * 100
            }
        
        return analysis

# REAL usage
if __name__ == "__main__":
    questions = [
        "What is the capital of France?",
        "Explain photosynthesis process",
        "How does artificial intelligence work?",
        "What causes earthquakes?",
        "Who wrote Romeo and Juliet?"
    ]
    
    monitor = RealExpertMonitor("AmanPriyanshu/gpt-oss-4.2b-specialized-science-pruned-moe-only-4-experts")
    real_results = monitor.analyze_real_usage(questions)
    
    print("\n🎯 REAL EXPERT USAGE ANALYSIS:")
    for layer, data in real_results.items():
        if 'error' in data:
            print(f"❌ {data['error']}")
            continue
            
        print(f"\n📍 {layer}")
        print(f"   Total activations: {data['total_activations']}")
        print(f"   Top 3 experts:")
        for eid, pct in data['top_5'][:3]:
            print(f"      Expert {eid}: {pct:.1f}%")
        print(f"   Low usage experts: {len(data['low_usage_experts'])}")
        print(f"   Pruning potential: {data['pruning_potential']:.1f}%")
