"""
Intention:
Order - is direction of intention - find new max and min element always rewarded. 

Search:
Two iterators: ipatern, imemory, 
find same node, 
then move in each directions BFS style, Take next pattern node, find same in memory.
if X1, X2 input values.
Search could save corespondance edges. Get symilarity score.

Transformation:
base pattern, head  pattern,
 take base pattern node find corespodence in head pattern, go to next node.\
 
 create head entyty from head node (generation), 
 create same new node go backward by links to find value in base entity
 bind base entity node with new head entity node by edges Tr.
 (It is possible ambiguous - many to one, empty generated nodes, or emptybase entity)
We have two types of connection - cetain and uncertain. 
Because many to one possible as compression, and in same time when we do not know correct way.

Isomorphism:
when we find isomorphism - same process all candidates connect with pattern,
then we try to find correct pathes. 
We hate many arrows and hate long ancetain ways. 
We try to find certain structures - coordinates, splits, oobjects.

 Of many to one parents in one transformation and we have composition 
 with another check wich any in enother composition.
  OR and AND composition is add possible arrows and remove corespondently.
  Composition could be just continue path.
  Composition could be hiarachy - where one transformation generate Ea structure and 
  next transformation answer how to connect entitys in Ea with neighbour Ea.
  And upper hiararchy transformation (agregation or through another function)
  answer wich links imposible, or should be added.  
 If Node bae entity has down hiarachy Go down by T. 
 Then find same in head nodes but probably by different transformation - again each node, find same it pat, go back, take value.

 Save this all correspondence and add score. 
 Weights of importance edges are add to score.

 Transformation could be even T to flat N. 



 
 """