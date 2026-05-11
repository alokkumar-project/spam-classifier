import numpy as np
import pandas as pd
import pickle
import re
class RNN:
    def __init__(self,dataset,y_train,epoch=500,learning_rate=0.01,nueron=[3,1],target='Message',dimension=100):
        self.stop_words = {
          
            'a','an','the',
            'is','am','are',
            'was','were',
            'be','been','being',
            'the','and','or',
            'but','if','to',
            'of','in','on',
            'for','with','at',
            'by','from',
            'this','that',
            'these','those',
            'i','you','he',
            'she','it','we',
            'they'
}



        
        self.learning_rate=learning_rate
        self.dataset = dataset[target]
        self.y = y_train
        self.rnn_nueron = nueron[0]
        if(nueron[-1]>1):
            print('Invalid parameter')
            return
        
        self.training_vector()
        
        self.rnn_weights = np.random.randn(dimension,self.rnn_nueron)*0.01
        self.hidden_weights = np.random.randn(self.rnn_nueron,self.rnn_nueron)*0.01
        self.rnn_bais = np.zeros((1,self.rnn_nueron))
        
        
        

        self.weights = {}
        self.bais={}
        self.z={}
        self.a = {}
        self.dz={}
        self.dw = {}
        self.db ={}

        
        

        for i in range(1,len(nueron)):
            self.weights['W'+str(i)]=np.random.randn(nueron[i-1],nueron[i])*0.01
            self.bais['b'+str(i)]=np.zeros((1,nueron[i]))
        for alok in range(epoch):
            
            indices = np.random.permutation(len(dataset))
            self.dataset = self.dataset.iloc[indices].reset_index(drop=True)
            self.y = self.y.iloc[indices].reset_index(drop=True)
            epoch_loss=0
            for i in range(dataset.shape[0]):
                
                self.rnn_cashed = {}
                self.rnn_cashed[0]=np.zeros((1,self.rnn_nueron))
                
                current_sentence = self.dataset.iloc[i]
                new_words = self.text_preprocessing(current_sentence)
                
                vector_sentence = self.check_vector(new_words)
                if(len(vector_sentence)==0):
                    continue
                k=1
                
                all_hidden=[]
                for vector_word in vector_sentence:
                    
                    vector_word = vector_word.reshape(1,-1)
                    
                    self.z[k]= np.dot(vector_word,self.rnn_weights)+self.rnn_bais+np.dot(self.rnn_cashed[k-1],self.hidden_weights)
                    acti1 = self.tanh(self.z[k])
                    self.rnn_cashed[k] = acti1
                    all_hidden.append(self.rnn_cashed[k])
                    k = k+1
    
                
                
                #self.a['A0']=acti1
                all_hidden = np.array(all_hidden)
                self.a['A0']=np.mean(all_hidden,axis=0)
                
                if len(nueron)==2:
                    self.final_output = self.sigmoid(np.dot(self.a['A0'],self.weights['W1'])+self.bais['b1'])

                    self.dz['dz1']=(self.final_output-self.y.iloc[i])
                    self.dw['dw1']=np.dot(self.a['A0'].T,self.dz['dz1'])

                    self.db['db1'] = np.sum(self.dz['dz1'],axis=0,keepdims=True)
                else:
                    for d in range(1,len(nueron)-1):
                        self.z['z'+str(d)]=np.dot(self.a['A'+str(d-1)],self.weights['W'+str(d)])+self.bais['b'+str(d)]
                        acti = self.relu(self.z['z'+str(d)])
                        self.a['A'+str(d)]=acti
                    
                    self.final_output = self.sigmoid(np.dot(self.a['A'+str(d)],self.weights['W'+str(d+1)])+self.bais['b'+str(d+1)])

                

                
                #=======backpropogation=====================

                    self.dz['dz'+str(d+1)] =(self.final_output-self.y.iloc[i])
                    self.dw['dw'+str(d+1)] = np.dot(self.a['A'+str(d)].T,self.dz['dz'+str(d+1)])
    
                    #-=-=-=-=-=-=-=-=-=without_last layer-=-=-=-=-=-=-=-=---=-==--
    
                    for p in reversed(range(1,len(nueron)-1)):

                        self.dz['dz'+str(p)]=np.dot(self.dz['dz'+str(p+1)],self.weights['W'+str(p+1)].T)*self.relu_der(self.z['z'+str(p)])
                        self.dw['dw'+str(p)]=np.dot(self.a['A'+str(p-1)].T,self.dz['dz'+str(p)])


                eps = 1e-8

                actual = self.y.iloc[i]

                loss = -(

                    actual*np.log(
                        self.final_output + eps
                    )

                    +

                    (1-actual)*np.log(
                        1-self.final_output + eps
                    )
                )

                epoch_loss += loss.squeeze()
                
                if alok % 100 == 0 and i == 0:
                    
                    avg_loss = (
                    epoch_loss /
                    len(self.dataset)
                )

                    print(
                    f"Epoch:{alok} "
                    f"| Loss:{avg_loss:.6f} "
                    f"| Pred:{self.final_output.squeeze():.4f}"
                )

   
                    #print(f'Epoch:{alok} |Loss :{loss.squeeze():.6f} | Pred:{self.final_output.squeeze():.6f}')
                

                    
                #dh = np.dot(self.dz['dz1'],self.weights['W1'].T)
                dense_input_gradient=np.dot(self.dz['dz1'],self.weights['W1'].T)
                
                mean_gradient = (dense_input_gradient/(k-1))
                dh_next = mean_gradient
                
                self.d_rnn_weights = np.zeros_like(self.rnn_weights)
                self.d_hidden = np.zeros_like(self.hidden_weights)
                self.d_b1 = np.zeros_like(self.rnn_bais)

                for t in range(k-1,0,-1):
                    current_words = self.rnn_cashed[t]
                    current_word_vector = vector_sentence[t-1]
                    current_word_vector = current_word_vector.reshape(1,-1)

                    d_current = dh_next
                        

                    d_z1 = d_current*self.tan_der(current_words)
                    
                    self.d_rnn_weights = self.d_rnn_weights+np.dot(current_word_vector.T,d_z1)
                    self.d_hidden = self.d_hidden+np.dot(self.rnn_cashed[t-1].T,d_z1)
                    dh_next = np.dot(d_z1,self.hidden_weights.T)

                    self.d_b1 = self.d_b1+d_z1
                    
                self.d_hidden = np.clip(self.d_hidden,-5,5)
                self.d_rnn_weights = np.clip(self.d_rnn_weights,-5,5)


                    
                self.rnn_weights = self.rnn_weights - self.learning_rate*self.d_rnn_weights
                self.hidden_weights = self.hidden_weights-self.learning_rate*self.d_hidden
                
                self.rnn_bais = self.rnn_bais-self.learning_rate*self.d_b1

                for q in range(1,len(nueron)):
                    self.weights['W'+str(q)]=self.weights['W'+str(q)]-self.learning_rate*self.dw['dw'+str(q)]

                    self.db['db'+str(q)]=np.sum(self.dz['dz'+str(q)],axis=0,keepdims=True)
                    self.bais['b'+str(q)]=self.bais['b'+str(q)]-self.learning_rate*self.db['db'+str(q)]


                    
                
                
                
                
                
                
                        
                

                
            
    def tan_der(self,z):
        return 1-z**2
    def relu_der(self,z):
        return (z > 0).astype(float)
    def loss_function(self,y_hat):
        eps = 1e-8
        loss = -(self.y*(np.log(y_hat+eps))+(1-self.y)*(np.log(1-y_hat+eps)))
        return np.mean(loss)
        
    def sigmoid_der(self,sig):
        return sig*(1-sig)
        
    def sigmoid(self,number):
        #z = np.clip(number,-5,5)
        return 1/(1+np.exp(-number))
        
    def relu(self,number):
        return np.maximum(0,number)
    def tanh(self,number):
        return np.tanh(number)


    def predict(self,sentence):


        cleaned_sentence = self.text_preprocessing(sentence)
    
        vector_sentence = self.check_vector(cleaned_sentence)
    
        if len(vector_sentence) == 0:
            return "No valid words found"

    
        hidden_state = np.zeros((1,self.rnn_nueron))

        all_hidden=[]
        for vector_word in vector_sentence:
    
            vector_word = vector_word.reshape(1,-1)
    
            z = (
                np.dot(vector_word,self.rnn_weights)
                +
                self.rnn_bais
                +
                np.dot(hidden_state,self.hidden_weights)
            )
    
            hidden_state = self.tanh(z)
            all_hidden.append(hidden_state)
            
    

        all_hidden = np.array(all_hidden)
        
        A = np.mean(all_hidden,axis=0)
    
        if len(self.weights) == 1:
    
            output = self.sigmoid(
                np.dot(A,self.weights['W1'])
                +
                self.bais['b1']
            )
    
        else:
    
            total_layers = len(self.weights)
    
            for i in range(1,total_layers):
    
                z = (
                    np.dot(A,self.weights['W'+str(i)])
                    +
                    self.bais['b'+str(i)]
                )
    
                A = self.relu(z)
    
            output = self.sigmoid(
                np.dot(A,self.weights['W'+str(total_layers)])
                +
                self.bais['b'+str(total_layers)]
            )
    
        probability = output.squeeze()
    

    
        if probability >= 0.5:
    
            print(
                f"Spam | Probability: {probability:.4f}"
            )
    
        else:
    
            print(
                f"Not Spam | Probability: {probability:.4f}"
            )
        
    def text_preprocessing(self,sentence):
        sentence = sentence.lower()
        sentence = re.sub(r'\d+', ' ', sentence)
        sentence = re.sub(r'[^a-zA-Z\s]', ' ', sentence)
        word = sentence.split()
        


        new_sentence = []
        for i in word:
            if i not in self.stop_words:
                new_sentence.append(i)
            
            
            #print(current_sentence)
        return new_sentence
            
        
        
    def check_vector(self,sentence):
        vector_sentence = []
        words=sentence
        #words = sentence.lower().split()
        for j in words:
            if j in self.word_embedding:
                vector_sentence.append(self.word_embedding[j])
            else:
                vector_sentence.append(np.zeros(100))
        
        return np.array(vector_sentence)

        
    def training_vector(self):
        with open('embeddings.pkl','rb') as f:
            self.word_embedding = pickle.load(f)
            print("Loaded_successfully")
        
        
    