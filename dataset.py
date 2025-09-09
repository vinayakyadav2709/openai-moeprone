import re
from typing import List, Dict, Optional

class EmergencyDatasetHandler:
    """
    Handler for emergency situation dataset with questions.
    Parses structured text data containing emergency situations and generated questions.
    """
    
    def __init__(self, filepath: str):
        """Initialize with path to the dataset file."""
        self.filepath = filepath
        self.data = self._load_data()
    
    def _load_data(self) -> List[Dict]:
        """Load and parse dataset from the text file."""
        with open(self.filepath, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Split by situation markers
        situation_blocks = re.split(r'### SITUATION \d+ ###', content)[1:]
        situations = []
        
        for i, block in enumerate(situation_blocks, 1):
            # Split into situation description and questions
            parts = block.split('### GENERATED QUESTIONS ###')
            
            if len(parts) < 2:
                continue
            
            situation_text = parts[0].strip()
            questions_text = parts[1].strip()
            
            # Extract questions
            questions = self._extract_questions(questions_text)
            
            situations.append({
                'situation_number': i,
                'situation_text': situation_text,
                'questions': questions,
                'total_questions': len(questions)
            })
        
        return situations
    
    def _extract_questions(self, questions_text: str) -> List[str]:
        """Extract individual questions from the questions section."""
        questions = []
        lines = questions_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip headers and dividers
            if line.startswith('**') or line.startswith('===') or line.startswith('---'):
                continue
            
            # Remove numbering (1., 2., etc.)
            cleaned_line = re.sub(r'^\d+\.?\s*', '', line)
            
            # Skip very short lines or non-questions
            if len(cleaned_line) < 10:
                continue
            
            questions.append(cleaned_line)
        
        return questions
    
    def get_sample_questions(self, n: int = 50) -> List[str]:
        """Get a sample of n questions from the dataset."""
        all_questions = []
        for situation in self.data:
            all_questions.extend(situation['questions'])
        
        if len(all_questions) <= n:
            return all_questions
        
        # Return evenly distributed sample
        step = len(all_questions) // n
        return [all_questions[i * step] for i in range(n)]
    
    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        total_questions = sum(len(s['questions']) for s in self.data)
        avg_questions_per_situation = total_questions / len(self.data) if self.data else 0
        
        return {
            'total_situations': len(self.data),
            'total_questions': total_questions,
            'avg_questions_per_situation': round(avg_questions_per_situation, 2)
        }
    def __len__(self):
        """Return total number of situations."""
        return len(self.data)
    
    def __getitem__(self, index):
        """Allow indexing access to situations."""
        return self.data[index]
    
    def __iter__(self):
        """Allow iteration over situations."""
        return iter(self.data)

# Usage example for your MoE analysis:
if __name__ == "__main__":
    # Initialize dataset handler
    dataset = EmergencyDatasetHandler("/home/falcon/Downloads/raw_deepseek-r1_questions_dataset.txt")
    
    # Get statistics
    print("Dataset Statistics:")
    stats = dataset.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Get sample questions for analysis
    sample_questions = dataset.get_sample_questions(20)
    print(f"\nSample Questions ({len(sample_questions)}):")
    for i, q in enumerate(sample_questions[:5], 1):
        print(f"  {i}. {q}")
    
    # Filter medical emergencies
    medical_situations = dataset.filter_by_keywords(['heart attack', 'stroke', 'medical', 'bleeding'])
    print(f"\nMedical emergencies found: {len(medical_situations)}")
